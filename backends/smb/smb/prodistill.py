"""Progressive elementwise distillation for dense multimodal Qwen3.5."""
from __future__ import annotations
import copy
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor

from core.checkpoint_audit.checkpoints import Checkpoint
from . import adapter
from . import checkpoint_blocks
from .common import event
from .data import encode, input_record
from .prodistill_weights import Coefficients, finalize_checkpoint, mean_checkpoint


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def selections(cfg):
    result = {}
    for expert in cfg['experts']:
        name = expert['role']
        path = Path(cfg['training_sources'][name])
        records = []
        digest = hashlib.sha256()
        with path.open('rb') as f:
            for number,line in enumerate(f,1):
                digest.update(line)
                if line.strip():
                    records.append((number,json.loads(line)))
        chosen = random.Random(cfg['seed']).sample(records,cfg['samples_per_domain'])
        rows = [input_record(raw,name,path,n) for n,raw in chosen]
        if not all(row['images'] for row in rows):
            raise ValueError(f'{name}: visual distillation needs image-bearing calibration samples')
        result[name] = {'source':str(path),'pool_rows':len(records),'sha256':digest.hexdigest(),
                        'source_lines':[r['source_line'] for r in rows], 'rows':rows}
    return result


def schedule(n, steps, seed):
    rng = random.Random(seed)
    order = []
    while len(order)<steps:
        cycle = list(range(n))
        rng.shuffle(cycle)
        order.extend(cycle)
    return order[:steps]


def block_order(model, smoke, scope_policy=None):
    import re
    patterns = (scope_policy or {}).get('optimized_blocks') or [
        'model.visual.blocks.*', 'model.visual.merger.*', 'model.language_model.layers.*'
    ]
    def allowed(name):
        return any(re.match(p, name) or re.match(p, name + '.weight') for p in patterns)
    visual = [b for i in range(len(model.model.visual.blocks)) if allowed(b := f'model.visual.blocks.{i}')]
    text = [b for i in range(len(model.model.language_model.layers)) if allowed(b := f'model.language_model.layers.{i}')]
    merger = ['model.visual.merger'] if allowed('model.visual.merger') else []
    if not smoke:
        return visual + merger + text
    types = model.config.text_config.layer_types
    picked = (visual[:1]) + merger + [text[i] for i in sorted([types.index('linear_attention'), types.index('full_attention')]) if i < len(text)]
    return picked


def forward(model, block, hidden, kwargs, device, weights=None):
    module = model.get_submodule(block)
    x = hidden.to(device)
    kw = {} if block == 'model.visual.merger' else adapter.tree_to(kwargs,device)
    if block.startswith('model.language_model.'):
        kw.update(past_key_values=None,use_cache=False,attention_mask=None)
        if getattr(module, 'layer_type', getattr(module, 'block_type', None)) == 'full_attention':
            from transformers.masking_utils import create_causal_mask
            kw['attention_mask'] = create_causal_mask(config=model.config.text_config, inputs_embeds=x,
                attention_mask=torch.ones(x.shape[:2],device=device,dtype=torch.long),
                past_key_values=None, position_ids=kw.get('position_ids'))
    if weights is None:
        return module(x,**kw)
    return torch.func.functional_call(module, weights, (x,), kw, strict=False)


def capture_input(model, name, inputs):
    record = adapter.capture(model,name,inputs)
    if name.startswith('model.language_model.'):
        # The processor emits one unpadded prompt; rebuild the correct mask by layer type.
        if not inputs['attention_mask'].all():
            raise ValueError('ProDistill replay expects unpadded single-example inputs')
        record['kw'].pop('attention_mask',None)
    return record


def save_cache(path, item):
    torch.save(item,path)


def prepare_targets(student,teacher,readers,ids,rows,root,name,native,full_teacher,device):
    with torch.no_grad():
        for i in ids:
            role = list(rows)[i]
            if full_teacher != i:
                adapter.install_source(teacher,readers[i+1],prefix=None if native else name)
                full_teacher = i if native else None
            for j,_ in enumerate(rows[role]):
                key = f'{i}-{j}'
                state_path = root/(key+'.pt')
                if native:
                    inputs = torch.load(root/(key+'-input.pt'),weights_only=True)
                    a = capture_input(student,name,inputs)
                    b = capture_input(teacher,name,inputs)
                    state = {'student':a['h'],'teacher':b['h'],'s_kw':a['kw'],'t_kw':b['kw']}
                    save_cache(state_path, state)
                else:
                    state = torch.load(state_path,weights_only=True)
                y = forward(teacher,name,state['teacher'],state['t_kw'],device)
                if not torch.isfinite(y).all():
                    raise FloatingPointError(f'Nonfinite expert target in {name}/{role}/{j}')
                save_cache(root/(key+'-target.pt'),y.detach().cpu())
    return full_teacher


_TRAIN_SCORE_TILE_BYTES = 128 << 20


def training_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Recompute query tiles during backpropagation. Every tile attends to every key."""
    from torch.utils.checkpoint import checkpoint
    from transformers.models.qwen3_5.modeling_qwen3_5 import eager_attention_forward

    batch, heads, queries, _ = query.shape
    rows = max(1, _TRAIN_SCORE_TILE_BYTES // (4 * batch * heads * key.shape[-2]))
    if not torch.is_grad_enabled() or queries <= rows or dropout or kwargs.get('output_attentions'):
        return adapter.calibration_attention(module, query, key, value, attention_mask, scaling, dropout, **kwargs)

    def tile(q, k, v, mask):
        return eager_attention_forward(module, q, k, v, mask, scaling, dropout, **kwargs)[0]

    pieces = []
    for start in range(0, queries, rows):
        stop = min(start + rows, queries)
        mask = attention_mask
        if mask is not None and mask.ndim >= 2 and mask.size(-2) != 1:
            mask = mask[..., start:stop, :]
        pieces.append(checkpoint(tile, query[:, :, start:stop], key, value, mask,
                                 use_reentrant=False, preserve_rng_state=False))
    return torch.cat(pieces, dim=1), None


def configure_training_attention(block):
    from transformers.modeling_utils import AttentionInterface
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5VisionAttention
    AttentionInterface.register('prodistill_recompute_eager', training_attention)
    for submodule in block.modules():
        if isinstance(submodule, (Qwen3_5Attention, Qwen3_5VisionAttention)):
            config = copy.copy(submodule.config)
            config._attn_implementation = 'prodistill_recompute_eager'
            submodule.config = config


def optimize(student,readers,name,rows,ids,device,root,steps,lr,seed,smoke=False):
    module = student.get_submodule(name)
    configure_training_attention(module)
    coeff = Coefficients(module,name,readers,device,lr)
    roles = list(rows)
    orders = {i:schedule(len(rows[roles[i]]),steps,seed+i) for i in ids}
    trace = []
    rank = int(os.environ['RANK'])
    for step in range(steps):
        values = coeff.materialize()
        for v in values.values():
            v.requires_grad_(True)
        loss_sum = torch.zeros((),device=device)
        for i in ids:
            key = f'{i}-{orders[i][step]}'
            state = torch.load(root/(key+'.pt'),weights_only=True)
            target = torch.load(root/(key+'-target.pt'),weights_only=True).to(device)
            weights = {k:v.to(coeff.blocks[k][3]) for k,v in values.items()}
            y = forward(student,name,state['student'],state['s_kw'],device,weights)
            loss = torch.nn.functional.mse_loss(y.float(),target.float())
            (loss/len(roles)).backward()
            loss_sum += loss.detach()/len(roles)
        if dist.is_initialized():
            dist.all_reduce(loss_sum)
        if not loss_sum.isfinite().item():
            raise FloatingPointError(f'Nonfinite ProDistill loss in {name} step {step+1}')
        coeff.update(values,dist.is_initialized())
        if step==0 or (step+1)%50==0 or step+1==steps:
            trace.append({'step':step+1,'pre_update_loss':loss_sum.item()})
            if rank==0: event('prodistill_step',block=name,**trace[-1])
        del weights, values
    final = coeff.materialize()
    changed = 0
    with torch.no_grad():
        for key,p in module.named_parameters():
            value = final[key].to(p.dtype)
            if not torch.isfinite(value).all():
                raise FloatingPointError(f'Nonfinite optimized tensor {name}.{key}')
            changed += int(torch.count_nonzero(p!=value).item())
            p.copy_(value)
    unchanged_reason = None
    if smoke and changed == 0:
        if not any(torch.count_nonzero(d).item() for _,deltas,_,_ in coeff.blocks.values() for d in deltas):
            unchanged_reason = 'all_expert_task_vectors_zero'
        elif len(trace) == steps and all(row['pre_update_loss'] == 0 for row in trace):
            unchanged_reason = 'zero_loss_on_smoke_inputs'
        elif any(torch.any(a.detach() != 1/len(alphas)).item() for _,_,alphas,_ in coeff.blocks.values() for a in alphas):
            unchanged_reason = 'coefficient_update_below_weight_precision'
        else:
            raise RuntimeError('No observable ProDistill update or zero-loss explanation in '+name)
    return trace,changed,unchanged_reason


@torch.no_grad()
def advance(student,name,rows,ids,device,root,keep):
    for i in ids:
        for j in range(len(rows[list(rows)[i]])):
            key = f'{i}-{j}'
            path = root/(key+'.pt')
            target = root/(key+'-target.pt')
            if keep:
                item = torch.load(path,weights_only=True)
                item['student'] = forward(student,name,item['student'],item['s_kw'],device).detach().cpu()
                item['teacher'] = torch.load(target,weights_only=True)
                save_cache(path,item)
            else:
                path.unlink()
            target.unlink()


def run(owner):
    rank, world = int(os.environ['RANK']),int(os.environ['WORLD_SIZE'])
    device = 'cuda:'+os.environ['LOCAL_RANK']
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    if world>1:
        dist.init_process_group('nccl',timeout=timedelta(hours=2),device_id=torch.device(device))
    def sync():
        if world>1: dist.barrier()
    cfg = json.loads((owner/'config.json').read_text())
    req = json.loads((owner/'request.json').read_text())['request']
    if 'parameter_scope_policy' in cfg:
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from core.parameter_scope import activate
        activate(cfg['parameter_scope_policy'])
    settings = cfg['settings']
    smoke = settings['smoke']
    state = owner/'state'
    mean = state/'mean'
    readers = [Checkpoint(p) for p in [cfg['base_path'],*(e['path'] for e in cfg['experts'])]]
    roles = [e['role'] for e in cfg['experts']]
    ids = list(range(rank,len(roles),world))
    cache = state/f'cache-{rank}'
    cache.mkdir()
    if rank==0:
        selection = selections(cfg)
        write(state/'calibration_selection.json',selection)
        event('prodistill_mean_start',roles=roles)
        mean_checkpoint(readers,mean)
        event('prodistill_mean_ready')
    sync()
    data = json.loads((state/'calibration_selection.json').read_text())
    rows = {r:(data[r]['rows'][:2] if smoke else data[r]['rows']) for r in roles}
    processor = AutoProcessor.from_pretrained(cfg['base_path'],local_files_only=True)
    for i in ids:
        for j,row in enumerate(rows[roles[i]]):
            save_cache(cache/f'{i}-{j}-input.pt',encode(processor,row,settings))
    student = adapter.load_model({'base_path':str(mean)},device)
    teacher = copy.deepcopy(student)
    names = block_order(student, smoke, cfg.get('parameter_scope_policy'))
    if student.config.vision_config.deepstack_visual_indexes:
        raise ValueError('DeepStack visual fusion requires a dedicated replay adapter')
    full_teacher = None
    metrics = []
    updated = {}
    steps = 2 if smoke else settings['steps']
    store = None
    resume_path = os.environ.get('PRODISTILL_CHECKPOINT_DIR')
    if resume_path and rank == 0:
        signature = checkpoint_blocks.identity(cfg, data, names, readers, world)
        store = checkpoint_blocks.BlockStore(resume_path, signature)
        write(state/'recovered.json', store.restore(state))
    sync()
    recovered = json.loads((state/'recovered.json').read_text()) if resume_path else []
    if rank == 0 and resume_path:
        event('prodistill_resume', directory=resume_path, recovered=len(recovered), total=len(names))
    first_text = names.index('model.language_model.layers.0')
    for index,name in enumerate(names):
        native = smoke or index==0 or name=='model.language_model.layers.0'
        path = state/(name+'.safetensors')
        updated[name] = path
        keep = not smoke and index+1<len(names) and names[index+1]!='model.language_model.layers.0'
        if index < len(recovered):
            module = student.get_submodule(name)
            configure_training_attention(module)
            saved = load_file(str(path))
            with torch.no_grad():
                for key, p in module.named_parameters():
                    p.copy_(saved.pop(key))
            if saved:
                raise ValueError('Unexpected restored block keys in '+name)
            metrics.append(recovered[index])
            # Replay the exact original cache transitions, only in the segment feeding
            # the next unfinished block. The text boundary and every smoke block recapture natively.
            if not smoke and len(recovered)<len(names) and (index>=first_text or len(recovered)<first_text):
                full_teacher = prepare_targets(student,teacher,readers,ids,rows,cache,name,native,full_teacher,device)
                advance(student,name,rows,ids,device,cache,keep)
            continue
        if rank==0: event('prodistill_block',block=name,steps=steps)
        full_teacher = prepare_targets(student,teacher,readers,ids,rows,cache,name,native,full_teacher,device)
        trace,changed,reason = optimize(student,readers,name,rows,ids,device,cache,steps,
                                        settings['lr'],cfg['seed'],smoke=smoke)
        metrics.append({'block':name,'updates':steps,'changed_elements_vs_mean':changed,'unchanged_reason':reason,'loss':trace})
        if rank==0:
            save_file({k:v.detach().cpu().contiguous() for k,v in student.get_submodule(name).named_parameters()},
                      str(path),metadata={'format':'pt'})
            if store:
                store.commit(index,path,metrics[-1])
                event('prodistill_block_saved', block=name, completed=index+1, total=len(names), directory=resume_path)
        advance(student,name,rows,ids,device,cache,keep)
    del teacher,student
    torch.cuda.empty_cache()
    sync()
    if rank==0:
        output = Path(req['output'])
        finalize_checkpoint(mean,output,updated)
        out = Checkpoint(output)
        if out.weight_map != readers[0].weight_map or out.specs.keys()!=readers[0].specs.keys():
            raise RuntimeError('Published checkpoint index differs from Base')
        for k,a in out.specs.items():
            if any(a[t]!=readers[0].specs[k][t] for t in ('dtype','shape')):
                raise RuntimeError('Published tensor signature differs: '+k)
        result = dict(mode='smoke' if smoke else 'full',steps_per_block=steps,
                      samples_used_per_expert=len(rows[roles[0]]),tensor_count=len(out.specs),
                      shard_count=len(set(out.weight_map.values())),blocks=metrics,
                      parameter_treatment=cfg['parameter_treatment'])
        if smoke:
            reloaded = adapter.load_model({'base_path':str(output)},device)
            for name,path in updated.items():
                layer = dict(reloaded.get_submodule(name).named_parameters())
                for key,expected in load_file(str(path)).items():
                    if not torch.equal(layer[key].detach().cpu(),expected):
                        raise RuntimeError(f'Reloaded optimized weight differs: {name}.{key}')
            for k in ('model.language_model.embed_tokens.weight','lm_head.weight','model.language_model.norm.weight'):
                if not torch.equal(out.get(k),Checkpoint(mean).get(k)):
                    raise RuntimeError('Fixed mean differs: '+k)
            result['reloaded_and_checked']=True
        write(state/'verified.json',result)
        write(output/'prodistill_run_manifest.json',result)
        event('prodistill_verified',mode=result['mode'],tensors=result['tensor_count'],blocks=len(metrics))
    sync()
    if world>1:dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]))
