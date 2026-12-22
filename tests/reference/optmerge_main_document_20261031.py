"""Parallel (multi-GPU) OptMerge / wudi_merging2 runner — spawn edition.

Same math as ``optmerge_wudi2.py``, but shards the ~600 independent 2-D weight
matrices across N GPUs using the ``spawn`` start method (NOT fork).

Why spawn: transformers 5.x initializes CUDA while loading the model (e.g. the
flash-linear-attention fast-path check), so the parent has a live CUDA context
before we would fork — and PyTorch rejects that ("Cannot re-initialize CUDA in
forked subprocess"). ``spawn`` avoids the problem; the trade-off is that the
task vectors are handed to workers via per-rank shard files on disk instead of
copy-on-write shared memory.

Flow:
  parent: load base+experts -> build 3 task vectors -> shard the 2-D matrices
          across N ranks -> write one shard file per rank (dict name -> stacked
          [num_experts, m, n]) -> spawn N workers (one GPU each, loads its own
          shard, SVD+SGD, writes per-matrix .pt) -> assemble -> combine -> save.

RAM: peaks at base + experts + task vectors (~366GB) while loading/building, then
drops to ~base + one shard (~54GB + ~6GB) after freeing experts and task vectors.
"""

import argparse
import gc
import os
import shutil
import sys

import torch
import torch.multiprocessing as mp

from transformers import AutoProcessor

from optmerge_wudi2 import (
    DEFAULT_EXCLUDE_REGEX,
    DEFAULT_EXPERTS_FILE,
    DEFAULT_OUTPUT,
    TaskVector,
    load_model,
    read_experts,
)


def merge_one_matrix(param_name, vectors, iter_num=300):
    """Verbatim per-matrix solver (reduced SVD + SGD); returns merged [m,n] on CPU.

    vectors: [num_experts, m, n] on CPU, model dtype.
    """
    original_dtype = vectors.dtype
    if not torch.isfinite(vectors).all():
        raise ValueError(f"Non-finite input task vectors: {param_name}")
    if torch.count_nonzero(vectors) == 0:
        return torch.zeros_like(vectors[0], device="cpu")
    vectors = vectors.to(torch.float32).cuda()  # this worker's GPU (set_device)
    average_vector = vectors.mean(dim=0)
    low_rank_list, taskvector_list = [], []
    for i in range(vectors.shape[0]):
        vector = vectors[i]
        # Only the reduced SVD is needed: the reference's full_matrices=True SVD
        # was redundant (its `u` is unused and its `s`/`v` duplicate the reduced
        # SVD's top-k rows). ~2-4x speedup on non-square matrices, identical math.
        u, s, v = torch.linalg.svd(vector, full_matrices=False)
        reduced_index_s = int(s.shape[0] / vectors.shape[0])
        u = u[:, :reduced_index_s]
        s = s[:reduced_index_s]
        v = v[:reduced_index_s, :]
        # low-rank part: rows < reduced_index_s are s[i]*v[i,:], rest zero
        # (identical to the old S_matrix @ v_full_masked).
        low_rank = torch.zeros(vector.shape[0], vector.shape[1],
                               device=s.device, dtype=s.dtype)
        low_rank[:reduced_index_s] = s[:, None] * v
        low_rank_list.append(low_rank)
        taskvector_list.append(u @ torch.diag_embed(s) @ v)
        del u, s, v, low_rank
    low_rank = torch.stack(low_rank_list).to(original_dtype)
    taskvector = torch.stack(taskvector_list).to(original_dtype)

    merging_vector = torch.nn.Parameter(average_vector.to(original_dtype))
    optimizer = torch.optim.SGD([merging_vector], lr=1e-4, momentum=0.9)
    l2_norms = torch.square(torch.norm(
        vectors.reshape(vectors.shape[0], -1), p=2, dim=-1))
    # A zero task vector contributes zero numerator; use denominator 1 for it.
    # Retain FP32 norms to avoid BF16 underflow/overflow in normalization.
    l2_norms = torch.where(l2_norms == 0, torch.ones_like(l2_norms), l2_norms)
    del vectors, low_rank_list, taskvector_list
    torch.cuda.empty_cache()

    for i in range(iter_num):
        disturbing = merging_vector.unsqueeze(0) - taskvector
        inner = torch.matmul(disturbing, low_rank.transpose(1, 2))
        loss = torch.sum(torch.square(inner.float())
                         / l2_norms.unsqueeze(-1).unsqueeze(-1))
        if i % 50 == 0:
            print(f"  [{torch.cuda.current_device()}] {param_name} "
                  f"step {i}, loss {loss.item():.4f}", flush=True)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss: {param_name}, step={i}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return merging_vector.data.detach().cpu()


def _safe_name(name):
    return name.replace("/", "__").replace(".", "_")


def _worker(rank, shard_file, out_dir, iter_num):
    try:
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
        merged = merge_one_matrix(name, values, iter_num=iter_num)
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
                   help="Number of GPUs to shard the SVD+SGD solver across.")
    p.add_argument("--tmp_dir", default=None,
                   help="Dir for intermediate shard + result files (~50GB). "
                        "Defaults to <output_path>/.tmp_parallel. Use fast "
                        "LOCAL scratch if available.")
    p.add_argument("--keep_tmp", action="store_true",
                   help="Do not delete the intermediate files after merge.")
    return p.parse_args()


def main():
    args = parse_args()

    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16,
          "float32": torch.float32}[args.torch_dtype]
    exclude = DEFAULT_EXCLUDE_REGEX + (args.exclude or [])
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

    print(f"Loading base from {args.base} ...", flush=True)
    processor = AutoProcessor.from_pretrained(args.base, trust_remote_code=True)
    base_model = load_model(args.base, dt)

    print("Loading experts ...", flush=True)
    finetuned = [load_model(pth, dt) for pth in experts]

    # Fail before expensive merge if HF loading changed the input namespace.
    import json
    for path, model in zip([args.base] + experts, [base_model] + finetuned):
        with open(os.path.join(path, "model.safetensors.index.json")) as f:
            source_keys = set(json.load(f)["weight_map"])
        live_keys = set(model.state_dict())
        missing = source_keys - live_keys
        if live_keys - source_keys or any(not k.startswith("mtp.") for k in missing):
            raise ValueError(f"Loaded tensor namespace differs from checkpoint: {path}")
    print("Input tensor namespaces verified (only unused MTP may be omitted)", flush=True)
    print("Building task vectors ...", flush=True)
    tv_list = [TaskVector(pretrained_model=base_model, finetuned_model=m,
                          exclude_param_names_regex=exclude)
               for m in finetuned]
    del finetuned
    gc.collect()

    all_names = list(tv_list[0].task_vector_param_dict.keys())
    names_2d = [n for n in all_names
                if len(tv_list[0].task_vector_param_dict[n].shape) == 2
                and "lm_head" not in n]
    names_simple = [n for n in all_names if n not in names_2d]
    print(f"{len(names_2d)} matrices -> SVD+SGD (parallel across "
          f"{args.num_gpus} GPUs); {len(names_simple)} -> simple average",
          flush=True)

    # simple-average params now, before freeing the task vectors
    simple_merged = {}
    for n in names_simple:
        avg = tv_list[0].task_vector_param_dict[n].clone()
        for i, tv in enumerate(tv_list[1:], 1):
            avg += (tv.task_vector_param_dict[n] - avg) / (i + 1)
        simple_merged[n] = avg

    tmp_dir = args.tmp_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.output_path)), ".tmp_parallel")
    os.makedirs(tmp_dir, exist_ok=True)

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
    del tv_list
    gc.collect()

    print(f"Spawning {args.num_gpus} workers ...", flush=True)
    mp.set_start_method("spawn", force=True)
    procs = [mp.Process(target=_worker,
                        args=(r, shard_files[r], tmp_dir, args.iter_num))
             for r in range(args.num_gpus)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()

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

    from checkpoint_export import save_canonical
    save_canonical(base_model, processor, args.output_path)

    if args.keep_tmp:
        print(f"Keeping intermediate files in {tmp_dir}", flush=True)
    else:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
