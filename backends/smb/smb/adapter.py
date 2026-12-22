"""Qwen3.5 block replay: real vision + bridge + hybrid language attention.

Blocks, not individual linears, are the sequential unit in official RegMean++.
Full source models are read-only. One working model and CPU hidden-state buffers
are used; no teacher answers, full-vocabulary logits, or raw activation disk dump.
"""
from __future__ import annotations
from copy import copy
import inspect
import os
import re
import torch
from .common import event, finite, sha, family, selected


# Bound one FP32 score tile. Softmax still covers all key positions for every query.
_SCORE_TILE_BYTES = 256 * 1024**2


def calibration_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward

    batch, heads, queries, _ = query.shape
    rows = max(1, _SCORE_TILE_BYTES // (4 * batch * heads * key.size(2)))
    if queries <= rows or module.training or dropout or kwargs.get('output_attentions'):
        return eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout, **kwargs)

    output = query.new_empty((batch, queries, heads, value.size(-1)))
    for start in range(0, queries, rows):
        stop = min(start + rows, queries)
        mask = attention_mask
        if mask is not None and mask.ndim >= 2 and mask.size(-2) != 1:
            mask = mask[..., start:stop, :]
        tile, weights = eager_attention_forward(
            module, query[:, :, start:stop], key, value, mask, scaling, dropout, **kwargs)
        output[:, start:stop].copy_(tile)
        del tile, weights
    return output, None


def configure_calibration_attention(model):
    from transformers.modeling_utils import AttentionInterface
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

    # Keep the backbone's native eager mask construction and vision implementation.
    attention_config = copy(model.config.text_config)
    attention_config._attn_implementation = 'smb_calibration_eager'
    AttentionInterface.register('smb_calibration_eager', calibration_attention)
    for module in model.modules():
        if isinstance(module, Qwen3_5Attention):
            module.config = attention_config


def configure_cuda_cumsum_fallback():
    """Keep strict determinism on old CUDA builds without floating-point cumsum."""
    from functools import wraps
    from torch.utils._python_dispatch import TorchDispatchMode
    from transformers.models.qwen3_5 import modeling_qwen3_5

    original = modeling_qwen3_5.torch_chunk_gated_delta_rule
    if getattr(original, '_deterministic_cuda_cumsum', False):
        return

    class DeterministicCumsum(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func == torch.ops.aten.cumsum.default and args[0].is_cuda and args[0].is_floating_point():
                try:
                    return func(*args, **kwargs)
                except RuntimeError as exc:
                    if 'cumsum_cuda_kernel does not have a deterministic implementation' not in str(exc):
                        raise
                    source, *dims = args
                    return func(source.cpu(), *dims, **kwargs).to(source.device)
            return func(*args, **kwargs)

    @wraps(original)
    def deterministic_rule(*args, **kwargs):
        with DeterministicCumsum():
            return original(*args, **kwargs)

    deterministic_rule._deterministic_cuda_cumsum = True
    modeling_qwen3_5.torch_chunk_gated_delta_rule = deterministic_rule


def check_free_memory(device, free, total):
    min_free_gib = int(os.environ.get('SMB_MIN_FREE_GIB', '16'))
    event('device_memory', device=device, free_GiB=free/1024**3, total_GiB=total/1024**3,
          required_GiB=min_free_gib)
    if free < min_free_gib * 1024**3:
        raise ValueError(f'need {min_free_gib} GiB free on the explicitly selected device; no jobs stopped')


def environment(device, seed=42, threads=8, preflight=False):
    import transformers, safetensors
    from transformers import Qwen3_5ForConditionalGeneration
    if transformers.__version__ != '5.5.4':
        raise ValueError('requires transformers==5.5.4; do not replace the vendor torch installation')
    torch.set_num_threads(threads); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if device != 'cpu':
        if not re.fullmatch(r'cuda:\d+', device) or not torch.cuda.is_available():
            raise ValueError('invalid/unavailable CUDA device')
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise ValueError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
        torch.cuda.set_device(int(device.split(':')[1])); torch.empty(1,device=device)
        configure_cuda_cumsum_fallback()
        if preflight:
            check_free_memory(device, *torch.cuda.mem_get_info(int(device.split(':')[1])))
    return {'torch':torch.__version__, 'transformers':transformers.__version__,
            'safetensors':safetensors.__version__, 'qwen_modeling_sha256':sha(inspect.getfile(Qwen3_5ForConditionalGeneration)),
            'device_type':'cpu' if device == 'cpu' else torch.cuda.get_device_name(int(device.split(':')[1])),
            'attention':'eager', 'weights':'bfloat16', 'statistics':'float32',
            'deterministic':True, 'tf32':False, 'cpu_threads':threads, 'seed':seed}


def model_config(path):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if cfg.model_type != 'qwen3_5': raise ValueError('only audited Qwen3.5 dense VLM is supported')
    cfg._attn_implementation = 'eager'
    cfg.text_config._attn_implementation = 'eager'; cfg.vision_config._attn_implementation = 'eager'
    return cfg


def inventory(model, specs, solve_external_tables=False):
    names = [f'model.visual.blocks.{i}' for i in range(len(model.model.visual.blocks))]
    names += ['model.visual.merger']
    names += [f'model.language_model.layers.{i}' for i in range(len(model.model.language_model.layers))]
    blocks = []
    assigned = set()
    for i,name in enumerate(names):
        module = model.get_submodule(name)
        linears = [name+'.'+n+'.weight' for n,m in module.named_modules() if isinstance(m,torch.nn.Linear)
                   and selected(name+'.'+n+'.weight', specs[name+'.'+n+'.weight'])]
        if not linears:
            if name.startswith('model.visual.') and not any(selected(k,s) for k,s in specs.items() if k.startswith(name+'.')):
                continue
            raise ValueError('block has no supported selected linear: '+name)
        assigned.update(linears)
        blocks.append({'id':f'{i:03d}', 'name':name, 'family':family(name+'.weight'), 'linear_keys':linears})
        if name == 'model.visual.merger' and i:
            blocks[-1]['input_block'] = names[i-1]
    if solve_external_tables:
        from regmean.regmean_tables import TOKEN, HEAD, POSITION
        extra = []
        for key in (TOKEN, POSITION, HEAD):
            if key not in specs: continue
            if not selected(key,specs[key]): continue
            assigned.add(key)
            extra.append({'name':key[:-7], 'family':family(key), 'linear_keys':[key], 'table':True})
        blocks = [b for b in extra if b['linear_keys']!=[HEAD]] + blocks + [b for b in extra if b['linear_keys']==[HEAD]]
        for i,block in enumerate(blocks):
            block['id']=f'{i:03d}'
    rows = []
    from core.checkpoint_audit.checkpoints import FLOAT_DTYPES
    for i,(key,spec) in enumerate(sorted(specs.items())):
        action = 'operator' if key in assigned else 'mean_delta' if selected(key,spec) else 'copy_base'
        rows.append({'id':f'{i:06d}', 'key':key, 'shape':spec['shape'], 'source_dtype':spec['dtype'],
            'dtype':'BF16' if spec['dtype'] in FLOAT_DTYPES and not key.startswith('mtp.') else spec['dtype'],
            'family':family(key), 'action':action,
            'scaling_group':re.sub(r'\.(?:layers|blocks)\.\d+\.', '.', key)+'|'+str(spec['shape']) if action=='operator' else None})
    # Never silently treat a novel two-dimensional language matrix as unsupported.
    for row in rows:
        if row['action']=='mean_delta' and len(row['shape'])==2 and row['family']=='language':
            raise ValueError('unmapped selected language matrix: '+row['key'])
    return blocks,rows


def build_inventory(path, specs, solve_external_tables=False):
    from transformers import Qwen3_5ForConditionalGeneration
    with torch.device('meta'):
        model = Qwen3_5ForConditionalGeneration(model_config(path))
    result = inventory(model,specs,solve_external_tables)
    del model
    return result


def load_model(cfg, device):
    from transformers import Qwen3_5ForConditionalGeneration
    event('load_working_model_cpu', path=cfg['base_path'])
    model,info = Qwen3_5ForConditionalGeneration.from_pretrained(
        cfg['base_path'], config=model_config(cfg['base_path']), local_files_only=True,
        trust_remote_code=False, dtype=torch.bfloat16, attn_implementation='eager', output_loading_info=True)
    if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
        raise ValueError('loader missing/mismatched weights: '+str(info))
    if any(not key.startswith('mtp.') for key in info.get('unexpected_keys',())):
        raise ValueError('unexpected non-MTP loader weights')
    model.eval().requires_grad_(False)
    configure_calibration_attention(model)
    event('move_working_model_to_device', device=device)
    return model.to(device)


def tree_to(value, device):
    if isinstance(value,torch.Tensor): return value.detach().to(device=device).clone()
    if isinstance(value,tuple): return tuple(tree_to(v,device) for v in value)
    if isinstance(value,list): return [tree_to(v,device) for v in value]
    if isinstance(value,dict): return {k:tree_to(v,device) for k,v in value.items()}
    if value is None or type(value) in (bool,int,float,str): return value
    raise ValueError('unsupported replay state: '+str(type(value)))


def gpu_inputs(inputs, device):
    return {k:v.to(device=device,dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in inputs.items()}


class Captured(Exception): pass


@torch.no_grad()
def capture(model, block_name, inputs):
    """Capture native HF positional/multimodal arguments; abort before the block."""
    result = {}
    def before(module,args,kwargs):
        if result: raise ValueError('target block executed twice')
        if len(args)!=1: raise ValueError('unexpected block positional arguments')
        if kwargs.get('past_key_values') is not None: raise ValueError('KV state is not permitted')
        result.update({'h':tree_to(args[0],'cpu'), 'kw':tree_to(kwargs,'cpu')})
        raise Captured()
    handle = model.get_submodule(block_name).register_forward_pre_hook(before,with_kwargs=True)
    try:
        model.model.rope_deltas = None
        model.model(**gpu_inputs(inputs,next(model.parameters()).device), use_cache=False,
                    output_hidden_states=False,return_dict=True)
    except Captured: pass
    finally: handle.remove()
    if not result: raise ValueError('target block was not executed: '+block_name)
    return result


@torch.no_grad()
def replay(model, block, cached):
    module = model.get_submodule(block['name']); device = next(module.parameters()).device
    h,kw = cached['h'].to(device), tree_to(cached['kw'],device)
    if block['family']=='language':
        # Hybrid Qwen blocks alternate linear/full attention. A first-block mask
        # must NOT be blindly reused for later full-attention blocks.
        kw['past_key_values']=None; kw['use_cache']=False
        if getattr(module, 'layer_type', getattr(module, 'block_type', None))=='full_attention':
            from transformers.masking_utils import create_causal_mask
            kw['attention_mask']=create_causal_mask(config=model.config.text_config, inputs_embeds=h,
                attention_mask=torch.ones(h.shape[:2],device=device,dtype=torch.long),
                past_key_values=None,position_ids=kw.get('position_ids'))
        else: kw['attention_mask']=None
    output = module(h,**kw)
    if not isinstance(output,torch.Tensor): raise ValueError('unexpected block result')
    return {'h':finite(output,'block output').detach().cpu(), 'kw':cached['kw']}


@torch.no_grad()
def install_source(model, reader, prefix=None, *, exclude_prefixes=None):
    excluded = tuple(getattr(reader, 'exclude_prefixes', ()) if exclude_prefixes is None else exclude_prefixes)
    params = model.named_parameters() if prefix is None else (
        (prefix+'.'+k,v) for k,v in model.get_submodule(prefix).named_parameters())
    count = 0
    for key,param in params:
        if key.startswith(excluded):
            continue
        if key not in reader.specs: raise ValueError('missing source runtime parameter: '+key)
        source = reader.get(key)
        if source.shape != param.shape:
            raise ValueError(f'source shape mismatch: {key}, got {tuple(source.shape)}, expected {tuple(param.shape)}')
        param.copy_(finite(source,'source '+key).to(device=param.device,dtype=param.dtype)); count+=1
    if prefix is None: event('source_installed_in_memory', parameters=count, source=str(reader.root))


@torch.no_grad()
def fallback_value(row, readers):
    key = row['key']
    if row['action'] == 'expert_mean':
        from core.parameter_scope import equal_embedding_mean
        return finite(equal_embedding_mean(reader.get(key) for reader in readers[1:]), 'expert mean '+key)
    value = readers[0].get(key)
    finite(value, 'base '+key)
    if row['action'] == 'copy_base' and 'source_dtype' in row and row['dtype'] == row['source_dtype']:
        return value
    if row['action']!='copy_base':
        value = sum(finite(reader.get(key),'expert '+key).float() for reader in readers[1:]) / (len(readers)-1)
    return value.to(torch.bfloat16) if value.is_floating_point() and not key.startswith('mtp.') else value


@torch.no_grad()
def install_fallbacks(model, rows, readers, include_operator=False, prefix=None, visual_readers=None):
    params = dict(model.named_parameters())
    for row in rows:
        key=row['key']
        if key not in params or (prefix and not key.startswith(prefix+'.')): continue
        if row['action']=='operator' and not include_operator: continue
        src = visual_readers if (visual_readers is not None and row['family'] in ('vision', 'merger')) else readers
        params[key].copy_(fallback_value(row,src).to(params[key].device))


@torch.no_grad()
def install_values(model, values):
    params=dict(model.named_parameters())
    for key,value in values.items():
        if key not in params or params[key].shape!=value.shape: raise ValueError('invalid replay weight: '+key)
        params[key].copy_(finite(value,key).to(params[key].device,params[key].dtype))
