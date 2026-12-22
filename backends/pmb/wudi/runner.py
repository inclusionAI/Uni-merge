"""Variable-GPU WUDI runner. Derived from local OptMerge parallel I/O.
Mean init for test scope, sum otherwise. Adam lr=1e-5, 300 steps; BF16 solver by agreed experiment setting.
No SVD. Same with-vision parameter inclusion as optmerge_wudi2_parallel.py.
Raw task-vector shards are retained for future experiments.
"""
import argparse
import gc
import os
import shutil
import sys
import json
import time
import hashlib

import torch
import torch.multiprocessing as mp

from transformers import AutoProcessor

from model_io import (
    DEFAULT_EXCLUDE_REGEX,
    DEFAULT_EXPERTS_FILE,
    DEFAULT_OUTPUT,
    TaskVector,
    load_model,
    read_experts,
)


def merge_one_matrix(param_name, vectors, iter_num=300, initialization='sum'):
    start = time.perf_counter()
    if initialization == 'mean':
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from pmb.blocked_objective import solve
        return solve(vectors, 'wudi', iter_num, 1e-5, 'cuda')
    original_dtype = vectors.dtype
    # Same BF16 task-vector subtraction / solver storage as current OptMerge.
    vectors = vectors.cuda()
    norms = vectors.float().flatten(1).norm(dim=1).square().to(original_dtype)
    active = norms > 0
    if not bool(active.all()):
        print(f"ZERO_VECTOR {param_name}: {int((~active).sum())} zero-norm expert deltas; omitting zero-information terms", flush=True)
    if not bool(active.any()):
        return torch.zeros_like(vectors[0], device='cpu')
    if initialization != 'sum':
        raise ValueError(f'Unknown initialization: {initialization}')
    initial = vectors.float().sum(0).to(original_dtype)
    merged = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([merged], lr=1e-5)
    v = vectors[active]
    norms = norms[active]
    first_loss = None
    for step in range(iter_num):
        optimizer.zero_grad()
        loss = 0
        # Keep the reference's at-most-two-experts chunks for three experts.
        for offset in range(0, len(v), 2):
            chunk = v[offset:offset+2]
            inner = (merged.unsqueeze(0)-chunk) @ chunk.transpose(1, 2)
            loss = loss + (inner.square() / norms[offset:offset+2, None, None]).sum()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'{param_name}: non-finite loss at {step}')
        loss.backward()
        if not bool(torch.isfinite(merged.grad).all()):
            raise FloatingPointError(f'{param_name}: non-finite gradient at {step}')
        optimizer.step()
        if first_loss is None:
            first_loss = float(loss.detach())
        if step % 50 == 0 or step == iter_num-1:
            print(f"[{torch.cuda.current_device()}] {param_name} step={step} loss={float(loss.detach()):.9g}", flush=True)
    if not bool(torch.isfinite(merged).all()):
        raise FloatingPointError(f'{param_name}: non-finite result')
    torch.cuda.synchronize()
    print('MATRIX_METRICS ' + json.dumps(dict(name=param_name, gpu=torch.cuda.current_device(),
        seconds=time.perf_counter()-start, first_loss=first_loss,
        last_preupdate_loss=float(loss.detach()), delta_from_init=float((merged.detach().float()-initial.float()).norm()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated())), flush=True)
    return merged.detach().cpu()


def _safe_name(name):
    return name.replace("/", "__").replace(".", "_")


def _worker(rank, shard_file, out_dir, iter_num, initialization):
    try:
        torch.set_num_threads(4)
        torch.cuda.set_device(rank)
    except Exception as e:  # noqa: BLE001
        print(f"[gpu {rank}] ERROR: cannot use cuda:{rank}: {e}",
              file=sys.stderr, flush=True)
        sys.exit(1)
    shard = torch.load(shard_file, map_location="cpu")  # dict name -> [k,m,n]
    n = len(shard)
    for name, values in shard.items():
        print(f"[gpu {rank}] Processing {name} shape {tuple(values.shape)}",
              flush=True)
        merged = merge_one_matrix(name, values, iter_num=iter_num, initialization=initialization)
        torch.save(merged, os.path.join(out_dir, _safe_name(name) + ".pt"))
        del merged
    print(f"[gpu {rank}] done: {n} matrices", flush=True)


def _shard(names, numel_fn, num_gpus):
    """Greedy LPT: largest matrices first, each to the least-loaded worker."""
    ordered = sorted(names, key=lambda n: -numel_fn(n))
    loads = [0] * num_gpus
    buckets = [[] for _ in range(num_gpus)]
    for n in ordered:
        g = min(range(num_gpus), key=lambda i: loads[i])
        buckets[g].append(n)
        loads[g] += numel_fn(n)
    return buckets


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True,
                   help="Base (un-finetuned) Qwen3.5+ checkpoint path.")
    p.add_argument("--experts_file", default=DEFAULT_EXPERTS_FILE,
                   help="File listing expert paths (label: path per line).")
    p.add_argument("--experts", nargs="+", default=None,
                   help="Override expert paths directly instead of the file.")
    p.add_argument("--output_path", default=DEFAULT_OUTPUT)
    p.add_argument("--scaling_coefficient", type=float, default=1.0)
    p.add_argument("--torch_dtype", default="float16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--exclude", nargs="*", default=None,
                   help="Extra exclude regexes (appended to the defaults).")
    p.add_argument("--exclude_visual", action="store_true",
                   help="Exclude the vision tower (model.visual.*) from the "
                        "merge, keeping the base ViT. Default (off) merges the "
                        "ViT together with the LLM body.")
    p.add_argument("--iter_num", type=int, default=300)
    p.add_argument("--num_gpus", type=int, default=1,
                   help="Number of GPUs to shard the WUDI-Adam solver across.")
    p.add_argument("--tmp_dir", required=True,
                   help="Dir for intermediate shard + result files (~50GB). "
                        "Defaults to <output_path>/.tmp_parallel. Use fast "
                        "LOCAL scratch if available.")
    p.add_argument("--keep_tmp", action="store_true",
                   help="Do not delete the intermediate files after merge.")
    return p.parse_args()


def main():
    args = parse_args()

    started = time.perf_counter()
    if args.num_gpus < 1 or torch.cuda.device_count() < args.num_gpus:
        raise RuntimeError('Requested GPU count must be positive and no greater than visible GPUs')
    if os.path.exists(args.output_path):
        raise FileExistsError('Refusing to overwrite output: ' + args.output_path)
    if args.tmp_dir and os.path.exists(args.tmp_dir):
        raise FileExistsError('Use a fresh tmp directory; no stale result reuse')
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16,
          "float32": torch.float32}[args.torch_dtype]
    exclude = list(args.exclude or [])
    if "MERGE_PARAMETER_SCOPE_JSON" in os.environ:
        exclude = json.loads(os.environ["MERGE_PARAMETER_SCOPE_JSON"])["exclude_regex"]
    if args.exclude_visual:
        # The default list's bare "visual..*" is inert here: re.match anchors to
        # the string start and the params are named "model.visual.*", so that
        # pattern never excludes the ViT. Appending ".*visual.*" does the job.
        exclude.append(".*visual.*")

    experts = args.experts or read_experts(args.experts_file)
    for pth in [args.base] + experts:
        if not os.path.isdir(pth):
            print(f"ERROR: checkpoint dir not found (is it mounted here?): "
                  f"{pth}", file=sys.stderr, flush=True)
            sys.exit(1)

    os.makedirs(args.tmp_dir, exist_ok=False)
    manifest = dict(vars(args), experts_resolved=experts, method='wudi', optimizer='Adam', lr=1e-5,
                    zero_norm_policy='omit zero-information terms',
                    exclude_regex=exclude, torch_version=torch.__version__,
                    source_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
    from core.parameter_scope import policy
    scope_policy = policy('wudi')
    manifest['parameter_scope_policy'] = scope_policy
    initialization = scope_policy.get('initialization', 'mean')
    manifest['initialization'] = initialization
    manifest['checkpoint_files'] = {}
    for checkpoint in [args.base] + experts:
        entries = {}
        for filename in os.listdir(checkpoint):
            if filename.endswith(('.safetensors', '.json')):
                path = os.path.join(checkpoint, filename)
                stat = os.stat(path)
                entry = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)
                if filename in ('config.json', 'model.safetensors.index.json'):
                    entry['sha256'] = hashlib.sha256(open(path, 'rb').read()).hexdigest()
                entries[filename] = entry
        manifest['checkpoint_files'][checkpoint] = entries
    with open(os.path.join(args.tmp_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"Loading base from {args.base} ...", flush=True)
    processor = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)
    base_model = load_model(args.base, dt)

    print("Loading experts ...", flush=True)
    finetuned = [load_model(pth, dt) for pth in experts]

    print(f"TIMING load_models_seconds={time.perf_counter()-started:.3f}", flush=True)
    print("Building task vectors ...", flush=True)
    tv_list = [TaskVector(pretrained_model=base_model, finetuned_model=m,
                          exclude_param_names_regex=exclude)
               for m in finetuned]
    from core.parameter_scope import TOKEN_EMBEDDING, equal_embedding_mean
    expert_mean_set = set(scope_policy.get('expert_mean_keys', ()))
    averaged_embedding = None
    if TOKEN_EMBEDDING in expert_mean_set:
        averaged_embedding = equal_embedding_mean(m.get_input_embeddings().weight for m in finetuned)
    del finetuned
    gc.collect()

    all_names = list(tv_list[0].task_vector_param_dict.keys())
    solver_ndim = scope_policy.get('solver_ndim', 2)
    names_2d = [n for n in all_names
                if len(tv_list[0].task_vector_param_dict[n].shape) == solver_ndim
                and n not in expert_mean_set]
    names_simple = [n for n in all_names if n not in names_2d]
    if not names_2d or any(set(tv.task_vector_param_dict) != set(all_names) for tv in tv_list):
        raise ValueError(f'Unexpected merge scope: {len(names_2d)}, {len(names_simple)}')
    manifest['solver_names'] = names_2d
    manifest['average_names'] = names_simple
    with open(os.path.join(args.tmp_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"{len(names_2d)} matrices -> WUDI-Adam (parallel across "
          f"{args.num_gpus} GPUs); {len(names_simple)} -> simple average",
          flush=True)

    # simple-average params now, before freeing the task vectors
    simple_merged = {}
    simple_deltas = [n for n in names_simple if averaged_embedding is None or n != TOKEN_EMBEDDING]
    for n in simple_deltas:
        avg = tv_list[0].task_vector_param_dict[n].clone()
        for i, tv in enumerate(tv_list[1:], 1):
            avg += (tv.task_vector_param_dict[n] - avg) / (i + 1)
        simple_merged[n] = avg

    tmp_dir = args.tmp_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.output_path)), ".tmp_parallel")
    os.makedirs(tmp_dir, exist_ok=True)

    # Persist non-2D deltas too, before freeing experts/task vectors.
    torch.save({n: torch.stack([tv.task_vector_param_dict[n] for tv in tv_list])
                for n in simple_deltas}, os.path.join(tmp_dir, 'tv_non2d.pt'))
    print(f"Writing task-vector shards to {tmp_dir} ...", flush=True)
    buckets = _shard(names_2d,
                     lambda n: tv_list[0].task_vector_param_dict[n].numel(),
                     args.num_gpus)
    shard_files = []
    for r, bucket in enumerate(buckets):
        fp = os.path.join(tmp_dir, f"tv_shard_{r}.pt")
        shard = {n: torch.stack([tv.task_vector_param_dict[n]
                                 for tv in tv_list])
                 for n in bucket}
        torch.save(shard, fp)
        shard_files.append(fp)
        del shard
    with open(os.path.join(tmp_dir, 'TASK_VECTORS_COMPLETE'), 'w') as f:
        f.write(f'All {args.num_gpus} raw shards and non-2D deltas saved. See manifest.json.\n')
    del tv_list
    gc.collect()

    solver_started = time.perf_counter()
    print(f"TIMING preparation_seconds={solver_started-started:.3f}", flush=True)
    print(f"Spawning {args.num_gpus} workers ...", flush=True)
    mp.set_start_method("spawn", force=True)
    procs = [mp.Process(target=_worker,
                        args=(r, shard_files[r], tmp_dir, args.iter_num, initialization))
             for r in range(args.num_gpus)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()

    if any(pr.exitcode != 0 for pr in procs):
        raise RuntimeError('Worker failure: ' + str([pr.exitcode for pr in procs]))
    print(f"TIMING solve_wall_seconds={time.perf_counter()-solver_started:.3f}", flush=True)
    print("Assembling merged task vectors ...", flush=True)
    merged_dict = dict(simple_merged)
    for n in names_2d:
        fp = os.path.join(tmp_dir, _safe_name(n) + ".pt")
        if not os.path.isfile(fp):
            print(f"ERROR: missing result for {n} (expected {fp})",
                  file=sys.stderr, flush=True)
            sys.exit(1)
        merged_dict[n] = torch.load(fp, map_location="cpu")

    merged_tv = TaskVector(task_vector_param_dict=merged_dict)
    merged = merged_tv.combine_with_pretrained_model(
        pretrained_model=base_model,
        scaling_coefficient=float(args.scaling_coefficient))

    base_state = base_model.state_dict()
    for k, v in merged.items():
        if k in base_state:
            base_state[k] = v
    if averaged_embedding is not None:
        base_state[TOKEN_EMBEDDING] = averaged_embedding
    base_model.load_state_dict(base_state)

    os.makedirs(args.output_path, exist_ok=True)
    print(f"Saving merged model to {args.output_path} ...", flush=True)

    # Work around a deepspeed / pydantic-v2 clash on this host:
    #   save_pretrained -> unwrap_model -> accelerate.extract_model_from_parallel
    # unconditionally `import deepspeed`, and deepspeed breaks on pydantic v2
    # (`FieldInfo.required` was renamed `.is_required`, so the import raises
    # AttributeError). Our model is a plain nn.Module -- never wrapped in
    # DeepSpeed/DDP/FSDP -- so unwrapping is a no-op; replace it with identity
    # to skip the broken import entirely.
    import transformers.modeling_utils as _modeling_utils
    _modeling_utils.unwrap_model = lambda model, *a, **kw: model

    save_started = time.perf_counter()
    from checkpoint_export import save_canonical
    save_canonical(base_model, processor, args.output_path)

    timing = dict(save_seconds=time.perf_counter()-save_started, total_seconds=time.perf_counter()-started)
    with open(os.path.join(args.output_path, 'wudi_run_manifest.json'), 'w') as f:
        json.dump(dict(manifest, timing=timing), f, indent=2)
    print('TIMING ' + json.dumps(timing), flush=True)
    if args.keep_tmp:
        print(f"Keeping intermediate files in {tmp_dir}", flush=True)
    else:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
