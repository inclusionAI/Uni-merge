"""Read-only capacity gate. Estimates do not guarantee quotas or peak memory."""
import argparse
import json
import math
import os
from pathlib import Path
import sys


def cads_memory(cfg, reader):
    """Per replica, FP32 solve working set, and host caches at the configured cap."""
    from core.parameter_scope import activate, selected
    policy = cfg['parameter_scope_policy']
    activate(policy)
    k = len(cfg['experts'])
    freeze = cfg['settings']['cads_flow'].get('visual_policy') in ('freeze_vision', 'freeze_base')
    replica = workspace = widest = 0
    block_grams = {}
    for key, spec in reader.specs.items():
        if key.startswith('mtp.'):
            continue
        shape = spec['shape']
        replica += 2 * math.prod(shape)
        if len(shape) != 2 or not selected(key, spec) or key in policy.get('expert_mean_keys', ()):
            continue
        if freeze and key.startswith('model.visual.'):
            continue
        if key in ('model.language_model.embed_tokens.weight', 'model.embed_tokens.weight'):
            continue  # lookup frequencies, not a dense vocabulary Gram
        out, width = shape
        if key == 'lm_head.weight':
            out = min(out, 1024)  # head_solve streams vocabulary rows
        if key == 'model.visual.pos_embed.weight':
            width, out = shape
        block = key
        if key.startswith(('model.visual.blocks.', 'model.language_model.layers.')):
            block = '.'.join(key.split('.')[:4])
        elif key.startswith('model.layers.'):
            block = '.'.join(key.split('.')[:3])
        elif key.startswith('model.visual.merger.'):
            block = 'model.visual.merger'
        block_grams[block] = block_grams.get(block, 0) + 4 * width**2
        widest = max(widest, width)
        # Expert weights/deltas, initial and final updates, normalized and
        # mixed Grams, H, eigenvectors and FP32 eigensolver scratch.
        workspace = max(workspace, 4 * ((3*k + 6)*out*width + (3*k + 8)*width**2))
    options = cfg['settings']['cads_flow']
    general = options.get('general_samples', 256) if options.get('general_data') else 0
    if general:
        workspace += 8 * widest**2
    tokens = (k * cfg['samples_per_domain'] + general) * cfg['settings']['max_input_tokens']
    hidden = reader.config.get('text_config', {}).get('hidden_size') or reader.config.get('hidden_size', 0)
    block_bytes = max(block_grams.values(), default=0)
    workspace = max(workspace, block_bytes + 8 * widest**2)
    estimates = {'replica_bytes': replica, 'workspace_bytes': workspace,
                 'widest_input': widest, 'host_language_cache_bytes_at_cap': 2 * tokens * hidden * 2,
                 'host_gram_bytes_per_largest_block': (k + bool(general)) * block_bytes}
    floor = int(os.environ.get('SMB_MIN_FREE_GIB', '16')) * 1024**3
    # Models exceeding single-GPU capacity (e.g. Qwen3.5-MoE, Qwen3-MoE, Qwen4-35B-A3B,
    # Qwen3.8-Flash-Next) run under SMB block-streaming CPU<->GPU offload
    # (~6 GiB resident shell + active block; PLE n-gram tables remain CPU-pinned).
    moe_types = ('qwen3_5_moe', 'qwen3_vl_moe', 'qwen3_moe', 'qwen2_moe', 'qwen4_moe', 'qwen4_exp')
    is_offload = (reader.config.get('model_type') in moe_types
                  or replica > 48 * 1024**3
                  or os.environ.get('SMB_BLOCK_OFFLOAD') == '1')
    if is_offload:
        block_weight_bytes = {}
        shell_bytes = 0
        cpu_pinned_ple_bytes = 0
        for key, spec in reader.specs.items():
            if key.startswith('mtp.'):
                continue
            nbytes = 2 * math.prod(spec['shape'])
            if '.ple.ple_embedding.ngram_embedding.' in key:
                cpu_pinned_ple_bytes += nbytes
                continue
            if key.startswith('model.language_model.layers.'):
                blk = '.'.join(key.split('.')[:4])
                block_weight_bytes[blk] = block_weight_bytes.get(blk, 0) + nbytes
            elif key.startswith('model.layers.'):
                blk = '.'.join(key.split('.')[:3])
                block_weight_bytes[blk] = block_weight_bytes.get(blk, 0) + nbytes
            else:
                shell_bytes += nbytes
        gpu_replica = shell_bytes + max(block_weight_bytes.values(), default=0)
        estimates['block_offload'] = True
        estimates['gpu_replica_bytes'] = gpu_replica
        if cpu_pinned_ple_bytes:
            estimates['cpu_pinned_ple_bytes'] = cpu_pinned_ple_bytes
        return max(floor, gpu_replica + workspace), estimates
    return max(floor, replica + workspace), estimates


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True); p.add_argument('--method',required=True)
    p.add_argument('--gpus',required=True); args=p.parse_args()
    repo = str(Path(__file__).resolve().parents[1])
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from core.baseline import backend_for, emit
    from core.checkpoint_audit.checkpoints import Checkpoint
    import torch
    cfg=json.loads(Path(args.config).read_text()); k=len(cfg['experts'])
    reader=Checkpoint(cfg['base_path'])
    # Never size matrix workers from the copied embedding/lm_head matrices.
    import re
    matrix=max((math.prod(v['shape']) for name,v in reader.specs.items()
                if len(v['shape'])==2 and (name.startswith('model.visual.') or
                   name.startswith(('model.language_model.', 'model.layers.')) and not re.search(r'lm_head|norm|embed_tokens|bias',name))), default=0)
    estimates = {}
    if args.method in {'cads-flow','cads-flow-irls','calibflow'}:
        required, estimates = cads_memory(cfg, reader)
        devices=args.gpus.split(',')
    elif args.method in {'esm','regmean-plusplus','modulefit','expert-merging-plus','regmean'}:
        moe_types = ('qwen3_5_moe', 'qwen3_vl_moe', 'qwen3_moe', 'qwen2_moe', 'qwen4_moe', 'qwen4_exp')
        default_gib = '48' if (args.method == 'modulefit' and reader.config.get('model_type') in moe_types) else '78'
        required=int(os.environ.get('SMB_MIN_FREE_GIB', default_gib))*1024**3
        devices=args.gpus.split(',')
    else:
        # Includes simultaneous source/delta/stack/workspaces; exact SVD workspace
        # is vendor-dependent, so a failed doctor still stops before the full run.
        required=max(16*1024**3, int(matrix*4*(6*k+20)))
        devices=args.gpus.split(',')
    if not torch.cuda.is_available(): raise ValueError('CUDA runtime unavailable')
    records=[]
    for raw in devices:
        idx=int(raw)
        if idx>=torch.cuda.device_count(): raise ValueError('GPU index unavailable: '+raw)
        torch.cuda.set_device(idx); torch.empty(1,device='cuda:'+raw)
        free,total=torch.cuda.mem_get_info(idx)
        records.append({'gpu':idx,'free_GiB':free/1024**3,'required_GiB':required/1024**3})
        if free<required:
            raise ValueError(f'GPU {raw} has {free/1024**3:.2f} GiB free, need {required/1024**3:.2f} GiB; no other process stopped')
    emit('RESOURCE_PREFLIGHT',gpus=records,experts=k,quota_guaranteed=False,
         memory_estimates=estimates,
         method_parallelism=('matrix_parallel' if backend_for(args.method)=='pmb' or args.method=='wudi' else
             'teacher_parallel_student_single_gpu' if args.method=='expert-merging-plus' else 'layer_partitioned_calibration' if args.method=='regmean' else 'ordered_blocks_expert_operator_parallel'))


if __name__=='__main__': main()
