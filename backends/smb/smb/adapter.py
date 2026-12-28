"""Qwen3.5 block replay: real vision + bridge + hybrid language attention.

Blocks, not individual linears, are the sequential unit in official RegMean++.
Full source models are read-only. One working model and CPU hidden-state buffers
are used; no teacher answers, full-vocabulary logits, or raw activation disk dump.
"""
from __future__ import annotations
from contextlib import contextmanager
from copy import copy
import inspect
import os
from pathlib import Path
import re
import torch
from .common import event, finite, sha, family, selected


# Bound one FP32 score tile. Softmax still covers all key positions for every query.
_SCORE_TILE_BYTES = 256 * 1024**2
QWEN4_MOE_MODEL_TYPES = ('qwen4_moe', 'qwen4_exp')
QWEN_VLM_MOE_MODEL_TYPES = ('qwen3_5_moe', 'qwen3_vl_moe', 'qwen4_moe', 'qwen4_exp')
QWEN_TEXT_MOE_MODEL_TYPES = ('qwen3_moe', 'qwen2_moe')
QWEN_MOE_MODEL_TYPES = QWEN_VLM_MOE_MODEL_TYPES + QWEN_TEXT_MOE_MODEL_TYPES
GEMMA4_MODEL_TYPES = ('gemma4_unified', 'gemma4')
SUPPORTED_SMB_MODEL_TYPES = ('qwen3_5', *GEMMA4_MODEL_TYPES, *QWEN_MOE_MODEL_TYPES)


def _language_model_and_prefix(model):
    inner = getattr(model, 'model', None)
    if inner is None:
        raise ValueError('unsupported model wrapper: missing .model attribute')
    lm = getattr(inner, 'language_model', None)
    if lm is not None:
        return lm, 'model.language_model'
    return inner, 'model'


def _has_visual(model) -> bool:
    vis = getattr(getattr(model, 'model', None), 'visual', None)
    return vis is not None and hasattr(vis, 'blocks')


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
    if getattr(model.config, 'model_type', 'qwen3_5') != 'qwen3_5':
        return
    from transformers.modeling_utils import AttentionInterface
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention

    # Keep the backbone's native eager mask construction and vision implementation.
    attention_config = copy(model.config.text_config)
    attention_config._attn_implementation = 'smb_calibration_eager'
    AttentionInterface.register('smb_calibration_eager', calibration_attention)
    for module in model.modules():
        if isinstance(module, Qwen3_5Attention):
            module.config = attention_config


def configure_cuda_cumsum_fallback(model_type='qwen3_5'):
    """Keep strict determinism on old CUDA builds without floating-point cumsum."""
    if model_type == 'qwen3_5':
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mod
    elif model_type == 'qwen3_5_moe':
        try:
            from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as mod
        except ImportError:
            return
    elif model_type == 'qwen4_moe':
        try:
            from transformers.models.qwen4_moe import modeling_qwen4_moe as mod
        except ImportError:
            return
    elif model_type == 'qwen4_exp':
        try:
            from transformers.models.qwen4_exp import modeling_qwen4_exp as mod
        except ImportError:
            return
    else:
        return
    original = getattr(mod, 'torch_chunk_gated_delta_rule', None)
    if original is None or getattr(original, '_deterministic_cuda_cumsum', False):
        return
    from functools import wraps
    from torch.utils._python_dispatch import TorchDispatchMode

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
    mod.torch_chunk_gated_delta_rule = deterministic_rule


def check_free_memory(device, free, total):
    min_free_gib = int(os.environ.get('SMB_MIN_FREE_GIB', '16'))
    event('device_memory', device=device, free_GiB=free/1024**3, total_GiB=total/1024**3,
          required_GiB=min_free_gib)
    if free < min_free_gib * 1024**3:
        raise ValueError(f'need {min_free_gib} GiB free on the explicitly selected device; no jobs stopped')


def _resolve_model_class(model_type):
    import transformers
    if model_type == 'qwen3_5':
        from transformers import Qwen3_5ForConditionalGeneration
        return Qwen3_5ForConditionalGeneration
    if model_type == 'qwen3_5_moe':
        cls = getattr(transformers, 'Qwen3_5MoeForConditionalGeneration', None)
        if cls is not None:
            return cls
        return getattr(transformers, 'AutoModelForImageTextToText', transformers.AutoModel)
    if model_type == 'qwen3_vl_moe':
        cls = getattr(transformers, 'Qwen3VLMoeForConditionalGeneration', None)
        if cls is not None:
            return cls
        return getattr(transformers, 'AutoModelForImageTextToText', transformers.AutoModel)
    if model_type == 'qwen3_moe':
        cls = getattr(transformers, 'Qwen3MoeForCausalLM', None)
        if cls is not None:
            return cls
        return getattr(transformers, 'AutoModelForCausalLM', transformers.AutoModel)
    if model_type == 'qwen2_moe':
        cls = getattr(transformers, 'Qwen2MoeForCausalLM', None)
        if cls is not None:
            return cls
        return getattr(transformers, 'AutoModelForCausalLM', transformers.AutoModel)
    if model_type == 'qwen4_moe':
        cls = getattr(transformers, 'Qwen4MoeForConditionalGeneration', None)
        if cls is not None:
            return cls
        return getattr(transformers, 'AutoModelForImageTextToText', transformers.AutoModel)
    if model_type == 'qwen4_exp':
        cls = getattr(transformers, 'Qwen4ExpForConditionalGeneration', None)
        if cls is not None:
            return cls
        return getattr(transformers, 'AutoModelForImageTextToText', transformers.AutoModel)
    if model_type == 'gemma4_unified':
        cls = getattr(transformers, 'Gemma4UnifiedForConditionalGeneration', None)
        if cls is not None:
            return cls
        return getattr(transformers, 'AutoModelForImageTextToText', transformers.AutoModel)
    if model_type == 'gemma4':
        cls = getattr(transformers, 'Gemma4ForConditionalGeneration', None)
        if cls is not None:
            return cls
        return getattr(transformers, 'AutoModelForImageTextToText', transformers.AutoModel)
    raise ValueError(f'unsupported model_type for SMB adapter: {model_type}')


def environment(device, seed=42, threads=8, preflight=False, model_type='qwen3_5'):
    import transformers, safetensors
    if model_type == 'qwen3_5' and transformers.__version__ != '5.5.4':
        raise ValueError('requires transformers==5.5.4; do not replace the vendor torch installation')
    model_cls = _resolve_model_class(model_type)
    torch.set_num_threads(threads); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    if device != 'cpu':
        if not re.fullmatch(r'cuda:\d+', device) or not torch.cuda.is_available():
            raise ValueError('invalid/unavailable CUDA device')
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise ValueError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
        torch.cuda.set_device(int(device.split(':')[1])); torch.empty(1,device=device)
        configure_cuda_cumsum_fallback(model_type)
        if preflight:
            check_free_memory(device, *torch.cuda.mem_get_info(int(device.split(':')[1])))
    return {'torch':torch.__version__, 'transformers':transformers.__version__,
            'safetensors':safetensors.__version__, 'qwen_modeling_sha256':sha(inspect.getfile(model_cls)),
            'device_type':'cpu' if device == 'cpu' else torch.cuda.get_device_name(int(device.split(':')[1])),
            'attention':'eager', 'weights':'bfloat16', 'statistics':'float32',
            'deterministic':True, 'tf32':False, 'cpu_threads':threads, 'seed':seed}


def model_config(path):
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if cfg.model_type not in SUPPORTED_SMB_MODEL_TYPES:
        raise ValueError(
            f'only audited Qwen/Gemma-4 VLM & MoE architectures are supported; '
            f'got {cfg.model_type} (supported: {SUPPORTED_SMB_MODEL_TYPES})'
        )
    cfg._attn_implementation = 'eager'
    if hasattr(cfg, 'text_config') and cfg.text_config is not None:
        cfg.text_config._attn_implementation = 'eager'
    if hasattr(cfg, 'vision_config') and cfg.vision_config is not None:
        cfg.vision_config._attn_implementation = 'eager'
    if cfg.model_type in QWEN_MOE_MODEL_TYPES:
        cfg._experts_implementation = 'eager'
        if hasattr(cfg, 'text_config') and cfg.text_config is not None:
            cfg.text_config._experts_implementation = 'eager'
    return cfg


def inventory(model, specs, solve_external_tables=False):
    from core.parameter_scope import is_sliced_3d
    names = []
    if _has_visual(model):
        names += [f'model.visual.blocks.{i}' for i in range(len(model.model.visual.blocks))]
        if hasattr(model.model.visual, 'merger'):
            names += ['model.visual.merger']
    lm_mod, lm_prefix = _language_model_and_prefix(model)
    names += [f'{lm_prefix}.layers.{i}' for i in range(len(lm_mod.layers))]
    blocks = []
    assigned = set()
    for i,name in enumerate(names):
        module = model.get_submodule(name)
        linears = [name+'.'+n+'.weight' for n,m in module.named_modules() if isinstance(m,torch.nn.Linear)
                   and (name+'.'+n+'.weight') in specs
                   and selected(name+'.'+n+'.weight', specs[name+'.'+n+'.weight'])]
        sliced_3d = sorted(
            k for k, s in specs.items()
            if k.startswith(name + '.') and is_sliced_3d(k, s)
        )
        op_keys = linears + sliced_3d
        if not op_keys:
            if name.startswith('model.visual.') and not any(selected(k,s) for k,s in specs.items() if k.startswith(name+'.')):
                continue
            raise ValueError('block has no supported selected linear: '+name)
        assigned.update(op_keys)
        entry = {'id':f'{i:03d}', 'name':name, 'family':family(name+'.weight'), 'linear_keys':op_keys}
        if sliced_3d:
            entry['sliced_3d_keys'] = sliced_3d
        blocks.append(entry)
        if name == 'model.visual.merger' and i:
            blocks[-1]['input_block'] = names[i-1]
    if solve_external_tables:
        from regmean.regmean_tables import TOKEN_KEYS, HEAD, POSITION
        extra = []
        for key in (*TOKEN_KEYS, POSITION, HEAD):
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
    # On Qwen4-MoE / Qwen4-Exp, PLE n-gram lookup embeddings and the final
    # hyper_connection_mixer outside decoder layers intentionally fall back to mean_delta.
    is_q4 = getattr(getattr(model, 'config', None), 'model_type', 'qwen3_5') in QWEN4_MOE_MODEL_TYPES
    for row in rows:
        if row['action']=='mean_delta' and len(row['shape'])==2 and row['family']=='language':
            if is_q4 and (
                row['key'].startswith('model.language_model.hyper_connection_mixer.')
                or '.ple.ple_embedding.ngram_embedding.' in row['key']
            ):
                continue
            raise ValueError('unmapped selected language matrix: '+row['key'])
    return blocks,rows


def build_inventory(path, specs, solve_external_tables=False):
    cfg = model_config(path)
    model_cls = _resolve_model_class(cfg.model_type)
    with torch.device('meta'):
        model = model_cls.from_config(cfg) if hasattr(model_cls, 'from_config') and cfg.model_type in (*QWEN_MOE_MODEL_TYPES, *GEMMA4_MODEL_TYPES) else model_cls(cfg)
    result = inventory(model,specs,solve_external_tables)
    del model
    return result


def compute_device(model):
    dev = getattr(model, '_smb_compute_device', None)
    if dev is not None:
        return dev
    return next(model.parameters()).device


def _should_block_offload(model, device):
    if str(device) == 'cpu':
        return False
    override = os.environ.get('SMB_BLOCK_OFFLOAD')
    if override == '1':
        return True
    if override == '0':
        return False
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    param_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    _, total_mem = torch.cuda.mem_get_info(int(str(device).split(':')[1]))
    return param_bytes > int(0.65 * total_mem)


def _pin_cpu_ngram_embeddings(model):
    """Keep Qwen4-MoE's 40.96 GB PLE n-gram lookup table permanently on CPU.

    Hugging Face Qwen4MoeTextNGramEmbedding.forward already reads
    ``self.ngram_embedding.weight.device`` and transfers only the looked-up
    batch tensor, so keeping the table on CPU saves 38.15 GiB of GPU VRAM per
    lane and avoids moving 40.96 GB over PCIe on layers.1.
    """
    import types
    pinned = 0
    for name, mod in model.named_modules():
        if name.endswith('.ple.ple_embedding.ngram_embedding') and isinstance(mod, torch.nn.Embedding):
            if getattr(mod, '_smb_cpu_pinned', False):
                continue
            def _pinned_apply(self, fn, recurse=True):
                return self
            mod._apply = types.MethodType(_pinned_apply, mod)
            mod._smb_cpu_pinned = True
            pinned += 1
    return pinned


def load_model(cfg, device):
    mcfg = model_config(cfg['base_path'])
    model_cls = _resolve_model_class(mcfg.model_type)
    event('load_working_model_cpu', path=cfg['base_path'], model_type=mcfg.model_type)
    load_kw = dict(
        config=mcfg, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16, attn_implementation='eager', output_loading_info=True,
    )
    if hasattr(model_cls, 'set_use_kernels'):
        load_kw['use_kernels'] = False
    model,info = model_cls.from_pretrained(cfg['base_path'], **load_kw)
    if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
        raise ValueError('loader missing/mismatched weights: '+str(info))
    tied = getattr(getattr(mcfg, 'text_config', mcfg), 'tie_word_embeddings', getattr(mcfg, 'tie_word_embeddings', False))
    if any(not key.startswith('mtp.') and not (tied and key == 'lm_head.weight') for key in info.get('unexpected_keys',())):
        raise ValueError('unexpected non-MTP loader weights')
    model.eval().requires_grad_(False)
    configure_calibration_attention(model)
    model._smb_compute_device = torch.device(device)
    base_tag = str(Path(cfg['base_path']).resolve())
    model._smb_full_source_tag = base_tag
    model._smb_sharded_installed = {
        k: base_tag for k, _ in model.named_parameters()
        if '.ple.ple_embedding.ngram_embedding.weight' in k
    }
    if _should_block_offload(model, device):
        model._smb_offload = True
        pinned_ple = _pin_cpu_ngram_embeddings(model)
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        event('working_model_block_offload', device=str(device), model_GiB=round(param_bytes / 1024**3, 2), cpu_pinned_ple=pinned_ple)
        return model
    model._smb_offload = False
    event('move_working_model_to_device', device=device)
    return model.to(device)


@contextmanager
def active_block(model, block_name):
    """Stream one block onto compute_device when block-offload mode is enabled (re-entrant)."""
    if not getattr(model, '_smb_offload', False):
        yield
        return
    dev = compute_device(model)
    module = model.get_submodule(block_name)
    if any(p.device == dev for p in module.parameters()):
        yield
        return
    module.to(dev)
    try:
        yield
    finally:
        module.to('cpu')
        if dev.type == 'cuda':
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()


def _offload_partitions(model):
    """Split model into tiny resident shell (~2 GB) and heavy streaming layers (~110 GB)."""
    resident = []
    stream_layers = []
    inner = getattr(model, 'model', None)
    if inner is not None:
        for vis_attr in ('visual', 'vision_embedder', 'vision_tower', 'embed_vision', 'multi_modal_projector', 'embed_audio', 'audio_tower'):
            vis = getattr(inner, vis_attr, None)
            if vis is not None:
                resident.append(vis)
        lm = getattr(inner, 'language_model', None) or inner
        for attr in ('embed_tokens', 'rotary_emb', 'rotary_emb_local', 'hyper_connection_mixer', 'norm'):
            sub = getattr(lm, attr, None)
            if sub is not None:
                resident.append(sub)
        layers = getattr(lm, 'layers', None)
        if layers is not None:
            stream_layers.extend(list(layers))
    lm_head = getattr(model, 'lm_head', None)
    if lm_head is not None:
        resident.append(lm_head)
    return resident, stream_layers


@contextmanager
def prefix_offload_hooks(model):
    """Keep tiny shell (~2 GB) on compute_device and stream heavy layers one-by-one."""
    if not getattr(model, '_smb_offload', False):
        yield
        return
    dev = compute_device(model)
    resident, stream_layers = _offload_partitions(model)
    handles = []

    def _pre(mod, args, kwargs):
        mod.to(dev)
        return tree_to(args, dev), tree_to(kwargs, dev)

    def _post(mod, args, kwargs, out):
        mod.to('cpu')
        return out

    for mod in resident:
        mod.to(dev)
    for mod in stream_layers:
        handles.append(mod.register_forward_pre_hook(_pre, with_kwargs=True))
        handles.append(mod.register_forward_hook(_post, with_kwargs=True))
    try:
        yield
    finally:
        for h in handles:
            h.remove()
        for mod in stream_layers:
            mod.to('cpu')
        for mod in resident:
            mod.to('cpu')
        if dev.type == 'cuda':
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()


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
        if kwargs.get('past_key_values') is not None or kwargs.get('cache') is not None:
            raise ValueError('KV state is not permitted')
        result.update({'h':tree_to(args[0],'cpu'), 'kw':tree_to(kwargs,'cpu')})
        raise Captured()
    dev = compute_device(model)
    with prefix_offload_hooks(model):
        handle = model.get_submodule(block_name).register_forward_pre_hook(before,with_kwargs=True)
        try:
            if hasattr(model.model, 'rope_deltas'):
                model.model.rope_deltas = None
            model.model(**gpu_inputs(inputs,dev), use_cache=False,
                        output_hidden_states=False,return_dict=True)
        except Captured: pass
        finally: handle.remove()
    if not result: raise ValueError('target block was not executed: '+block_name)
    return result


def _call_causal_mask(fn, text_cfg, h, device, pos_ids):
    """Invoke HF masking_utils helper safely across transformers 5.5.4 and newer 5.x releases."""
    if not hasattr(text_cfg, '_attn_implementation'):
        return None
    params = inspect.signature(fn).parameters
    kwargs = dict(
        config=text_cfg,
        inputs_embeds=h,
        attention_mask=torch.ones(h.shape[:2], device=device, dtype=torch.long),
        position_ids=pos_ids,
    )
    if 'cache' in params:
        kwargs['cache'] = None
    elif 'past_key_values' in params:
        kwargs['past_key_values'] = None
    return fn(**kwargs)


def gemma4_layer_kwargs(model, module, h, kw, device):
    """Refresh per-layer causal/sliding attention mask and RoPE for hybrid Gemma-4 layers."""
    kw['past_key_values'] = None
    kw['use_cache'] = False
    layer_type = getattr(module, 'layer_type', getattr(module, 'attention_type', None))
    text_cfg = getattr(model.config, 'text_config', model.config)
    pos_ids = kw.get('position_ids')
    if pos_ids is None:
        pos_ids = torch.arange(h.shape[1], device=device, dtype=torch.long).unsqueeze(0)
    try:
        from transformers import masking_utils
        if layer_type == 'sliding_attention' and hasattr(masking_utils, 'create_sliding_window_causal_mask'):
            mask = _call_causal_mask(masking_utils.create_sliding_window_causal_mask, text_cfg, h, device, pos_ids)
            if mask is not None:
                kw['attention_mask'] = mask
        elif hasattr(masking_utils, 'create_causal_mask'):
            mask = _call_causal_mask(masking_utils.create_causal_mask, text_cfg, h, device, pos_ids)
            if mask is not None:
                kw['attention_mask'] = mask
    except Exception:
        pass
    lm, _ = _language_model_and_prefix(model)
    if layer_type == 'sliding_attention' and hasattr(lm, 'rotary_emb_local'):
        kw['position_embeddings'] = lm.rotary_emb_local(h, pos_ids)
    elif hasattr(lm, 'rotary_emb'):
        rotary = lm.rotary_emb
        sig = inspect.signature(rotary.forward)
        if 'layer_type' in sig.parameters and layer_type is not None:
            kw['position_embeddings'] = rotary(h, pos_ids, layer_type=layer_type)
        elif layer_type == 'full_attention' and hasattr(lm, 'rotary_emb_local'):
            kw['position_embeddings'] = rotary(h, pos_ids)
    return kw


@torch.no_grad()
def replay(model, block, cached):
    module = model.get_submodule(block['name'])
    device = compute_device(model) if getattr(model, '_smb_offload', False) else next(module.parameters()).device
    h,kw = cached['h'].to(device), tree_to(cached['kw'],device)
    if block['family']=='language':
        mtype = getattr(getattr(model, 'config', None), 'model_type', 'qwen3_5')
        if mtype in QWEN4_MOE_MODEL_TYPES:
            # Qwen4Moe/Qwen4Exp TextModel passes the same indexed_attention mask, conv_mask,
            # position_embeddings, and ple_input_ids to every decoder layer.
            kw['cache'] = None
            kw.pop('past_key_values', None)
            kw.pop('use_cache', None)
        elif mtype in GEMMA4_MODEL_TYPES:
            kw = gemma4_layer_kwargs(model, module, h, kw, device)
        elif mtype in ('qwen3_5', 'qwen3_5_moe'):
            # Hybrid Qwen3.5 / Qwen3.5-MoE blocks alternate linear/full attention. A first-block
            # mask must NOT be blindly reused for later full-attention blocks.
            kw['past_key_values']=None; kw['use_cache']=False
            if getattr(module, 'layer_type', getattr(module, 'block_type', None))=='full_attention':
                from transformers.masking_utils import create_causal_mask
                text_cfg = getattr(model.config, 'text_config', model.config)
                mask = _call_causal_mask(create_causal_mask, text_cfg, h, device, kw.get('position_ids'))
                kw['attention_mask'] = mask
            else: kw['attention_mask']=None
        else:
            # Uniform full-causal MoE architectures (Qwen3-MoE, Qwen2-MoE, Qwen3-VL-MoE).
            kw['past_key_values'] = None
            kw['use_cache'] = False
            if kw.get('attention_mask') is None:
                try:
                    from transformers.masking_utils import create_causal_mask
                    text_cfg = getattr(model.config, 'text_config', model.config)
                    mask = _call_causal_mask(create_causal_mask, text_cfg, h, device, kw.get('position_ids'))
                    if mask is not None:
                        kw['attention_mask'] = mask
                except ImportError:
                    pass
    output = module(h,**kw)
    if isinstance(output, tuple):
        output = output[0]
    if not isinstance(output,torch.Tensor): raise ValueError('unexpected block result')
    return {'h':finite(output,'block output').detach().cpu(), 'kw':cached['kw']}


def _sharded_keys(specs, key):
    if not key.endswith('.weight'):
        return []
    stem = key[:-7] + '.shard_'
    matched = [sk for sk in specs if sk.startswith(stem) and sk.endswith('.weight')]
    if not matched:
        return []
    return sorted(matched, key=lambda s: int(s[len(stem):-7]))


@torch.no_grad()
def install_source(model, reader, prefix=None, *, exclude_prefixes=None):
    from core.checkpoint_audit.checkpoints import reader_touches_key
    excluded = tuple(getattr(reader, 'exclude_prefixes', ()) if exclude_prefixes is None else exclude_prefixes)
    is_virtual = getattr(reader, 'is_virtual_delta', getattr(reader, 'is_lora', False))
    is_full_reader = not is_virtual
    src_tag = str(Path(reader.root).resolve()) if (is_full_reader and not excluded) else None
    if src_tag is not None and getattr(model, '_smb_full_source_tag', None) == src_tag:
        if prefix is None:
            event('source_install_cache_hit', source=str(reader.root))
        return
    model._smb_full_source_tag = None
    params = model.named_parameters() if prefix is None else (
        (prefix+'.'+k,v) for k,v in model.get_submodule(prefix).named_parameters())
    sharded_cache = getattr(model, '_smb_sharded_installed', None)
    if sharded_cache is None:
        sharded_cache = {}
        model._smb_sharded_installed = sharded_cache
    count = 0
    for key,param in params:
        if key.startswith(excluded):
            continue
        if key not in reader.specs:
            shards = _sharded_keys(reader.specs, key)
            if not shards:
                raise ValueError('missing source runtime parameter: '+key)
            untouched_virtual = is_virtual and not any(reader.has_delta(sk) for sk in shards)
            tag = str(reader.base.root) if untouched_virtual else str(reader.root)
            if sharded_cache.get(key) != tag:
                offset = 0
                for sk in shards:
                    src_shard = finite(reader.get(sk), 'source ' + sk)
                    nrows = src_shard.shape[0]
                    param[offset:offset + nrows].copy_(src_shard.to(device=param.device, dtype=param.dtype))
                    offset += nrows
                if offset != param.shape[0]:
                    raise ValueError(f'sharded source row mismatch: {key}, got {offset}, expected {param.shape[0]}')
                sharded_cache[key] = tag
            count += 1
            continue
        source = reader.get(key)
        if source.shape != param.shape:
            raise ValueError(f'source shape mismatch: {key}, got {tuple(source.shape)}, expected {tuple(param.shape)}')
        param.copy_(finite(source,'source '+key).to(device=param.device,dtype=param.dtype)); count+=1
    if prefix is None:
        if src_tag is not None:
            model._smb_full_source_tag = src_tag
        event('source_installed_in_memory', parameters=count, source=str(reader.root))


@torch.no_grad()
def fallback_value(row, readers):
    from core.checkpoint_audit.checkpoints import reader_touches_key
    key = row['key']
    active = [reader for reader in readers[1:] if reader_touches_key(reader, key)]
    all_untouched_virtual = bool(active) and all(
        getattr(reader, 'is_virtual_delta', False) and not reader.has_delta(key) for reader in active
    )
    if row['action'] == 'expert_mean':
        if not active or all_untouched_virtual:
            value = readers[0].get(key)
            finite(value, 'base ' + key)
            return value.to(torch.bfloat16) if value.is_floating_point() and not key.startswith('mtp.') else value
        from core.parameter_scope import equal_embedding_mean
        return finite(equal_embedding_mean(reader.get(key) for reader in active), 'expert mean '+key)
    value = readers[0].get(key)
    finite(value, 'base '+key)
    if row['action'] == 'copy_base' or not active or all_untouched_virtual:
        if 'source_dtype' in row and row['dtype'] == row['source_dtype']:
            return value
        return value.to(torch.bfloat16) if value.is_floating_point() and not key.startswith('mtp.') else value
    value = sum(finite(reader.get(key),'expert '+key).float() for reader in active) / len(active)
    return value.to(torch.bfloat16) if value.is_floating_point() and not key.startswith('mtp.') else value


@torch.no_grad()
def install_fallbacks(model, rows, readers, include_operator=False, prefix=None, visual_readers=None):
    model._smb_full_source_tag = None
    params = dict(model.named_parameters())
    sharded_groups = {}
    for row in rows:
        key=row['key']
        if prefix and not key.startswith(prefix+'.'): continue
        if row['action']=='operator' and not include_operator: continue
        if key in params:
            src = visual_readers if (visual_readers is not None and row['family'] in ('vision', 'merger')) else readers
            params[key].copy_(fallback_value(row,src).to(params[key].device))
        elif '.shard_' in key and key.endswith('.weight'):
            stem, rest = key.rsplit('.shard_', 1)
            target = stem + '.weight'
            if target in params:
                sharded_groups.setdefault(target, []).append((int(rest[:-7]), row))
    if sharded_groups:
        sharded_cache = getattr(model, '_smb_sharded_installed', None)
        if sharded_cache is None:
            sharded_cache = {}
            model._smb_sharded_installed = sharded_cache
        for target, items in sharded_groups.items():
            if sharded_cache.get(target) == 'fallback':
                continue
            items.sort(key=lambda x: x[0])
            param = params[target]
            offset = 0
            for _, row in items:
                src = visual_readers if (visual_readers is not None and row['family'] in ('vision', 'merger')) else readers
                val = fallback_value(row, src)
                nrows = val.shape[0]
                param[offset:offset + nrows].copy_(val.to(device=param.device, dtype=param.dtype))
                offset += nrows
            if offset != param.shape[0]:
                raise ValueError(f'sharded fallback row mismatch: {target}, got {offset}, expected {param.shape[0]}')
            sharded_cache[target] = 'fallback'


@torch.no_grad()
def install_values(model, values):
    model._smb_full_source_tag = None
    params=dict(model.named_parameters())
    for key,value in values.items():
        if key not in params or params[key].shape!=value.shape: raise ValueError('invalid replay weight: '+key)
        params[key].copy_(finite(value,key).to(params[key].device,params[key].dtype))
