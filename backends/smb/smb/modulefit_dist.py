"""Multi-process `torchrun` (`torch.distributed`) accelerated ModuleFit engine (`nccl` / `gloo`).

Eliminates single-process Python GIL contention and host-disk activation I/O across 1..N nodes:
  1. Proportional expert-token owner assignment: when `world_size >= active_experts`, each rank owns
     calibration samples of at most one expert role (zero multi-expert checkpoint swapping per rank)
     and keeps only its ~1/W slice of rolling `student_cached` & `teacher_cached` boundary states in RAM.
  2. Distributed hierarchical closed-form Linear (`CatBal Native RegMean++`, `alpha = 0.3`): per-level
     device-resident FP64 Gram accumulation + single `dist.all_reduce` + parallel Cholesky solve across ranks.
  3. Zero-disk P2P PyTree redistribution (`dist.batch_isend_irecv` on NCCL / `isend`+`irecv` on Gloo):
     balances quadratic/linear sequence workloads before `attention` and `block`, and splits FFN tokens
     to within +-1 token per rank before `ffn`.
  4. Sequence Group Packing (`32768` tokens / `16` seqs) with precomputed frozen `input_layernorm`/`norm1`
     and packed post-attention MLP, `65536` FFN chunks, runtime-verified FlashAttention-2 / fused SDPA
     with `attention_mask=None`, single flat FP32 gradient `all_reduce`, and fused `Adam(foreach=True)`.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import timedelta
import gc
import inspect
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_flatten, tree_unflatten

from core.checkpoint_audit.checkpoints import load_inputs
from core.parameter_scope import activate, equal_embedding_mean, preset
from regmean.regmean_tables import HEAD, head_solve
from . import adapter, engine, modulefit as mf
from .common import clean, event, finite, lock, model_path, write
from .training_attention import configure_training_attention, RECOMPUTE_ATTN_IMPL

_DTYPE_TO_NAME = {
    torch.bfloat16: 'bf16',
    torch.float16: 'fp16',
    torch.float32: 'fp32',
    torch.float64: 'fp64',
    torch.int64: 'i64',
    torch.int32: 'i32',
    torch.int16: 'i16',
    torch.int8: 'i8',
    torch.bool: 'bool',
    torch.uint8: 'u8',
}
_NAME_TO_DTYPE = {v: k for k, v in _DTYPE_TO_NAME.items()}


def _all_gather_obj(obj):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def assign_sample_owners(rows, roles, token_meta, world_size: int) -> dict[str, int]:
    """Deterministically assign each `row['id']` to an owner rank `0 .. world_size - 1`.

    When `world_size >= len(active_roles)`, allocates `>= 1` dedicated ranks per active role
    proportionally to total calibration tokens so each rank loads at most ONE expert checkpoint.
    """
    by_role = {role: [r for r in rows if r['role'] == role] for role in roles}
    active_roles = [role for role in roles if by_role[role]]
    if not active_roles:
        return {}

    def _tok_len(row):
        rid = row['id']
        if token_meta and rid in token_meta:
            return max(1, int(token_meta[rid]['length']))
        return 1

    role_tokens = {role: sum(_tok_len(r) for r in by_role[role]) for role in active_roles}
    owners: dict[str, int] = {}

    if world_size >= len(active_roles):
        alloc = {role: 1 for role in active_roles}
        remaining = world_size - len(active_roles)
        for _ in range(remaining):
            best = max(active_roles, key=lambda r: (role_tokens[r] / alloc[r], -roles.index(r)))
            alloc[best] += 1
        cursor = 0
        for role in active_roles:
            k = alloc[role]
            pool = list(range(cursor, cursor + k))
            cursor += k
            loads = [0] * k
            ordered = sorted(enumerate(by_role[role]), key=lambda p: (-_tok_len(p[1]), p[0]))
            for _, row in ordered:
                idx = min(range(k), key=lambda i: (loads[i], i))
                owners[row['id']] = pool[idx]
                loads[idx] += _tok_len(row)
    else:
        loads = [0] * world_size
        ordered_roles = sorted(active_roles, key=lambda r: (-role_tokens[r], roles.index(r)))
        for role in ordered_roles:
            target = min(range(world_size), key=lambda r: (loads[r], r))
            for row in by_role[role]:
                owners[row['id']] = target
            loads[target] += role_tokens[role]
    return owners


def attention_routes(partitions: list[list[int]], full: bool) -> dict[tuple[int, int], int]:
    """Greedy length-balanced assignment minimizing cross-rank transfers on ties."""
    items = [
        (owner, i, length)
        for owner, lengths in enumerate(partitions)
        for i, length in enumerate(lengths)
    ]
    total = sum(t for _, _, t in items)
    squared = sum(t * t for _, _, t in items)
    loads = [0] * len(partitions)
    routes = {}
    for owner, i, t in sorted(items, key=lambda row: (-row[2], row[0], row[1])):
        target = min(range(len(loads)), key=lambda r: (loads[r], r != owner, r))
        routes[(owner, i)] = target
        loads[target] += t * squared + (t * t * total if full else 0)
    return routes


def token_routes(lengths: list[int]) -> list[tuple[int, int, int, int]]:
    """Compute exact `(src, dst, offset, count)` slices giving every rank `total // W` (+-1) tokens."""
    total = sum(lengths)
    if total == 0:
        return []
    q, r = divmod(total, len(lengths))
    targets = [q + (i < r) for i in range(len(lengths))]
    needs = [max(0, t - n) for t, n in zip(targets, lengths)]
    routes = []
    for src, length in enumerate(lengths):
        keep = min(targets[src], length)
        if keep > 0:
            routes.append((src, src, 0, keep))
        offset = keep
        for dst in range(len(lengths)):
            if offset >= length:
                break
            need = needs[dst]
            count = min(length - offset, need)
            if count > 0:
                routes.append((src, dst, offset, count))
                offset += count
                needs[dst] -= count
        if offset != length:
            raise RuntimeError(f'Token route conservation mismatch on rank {src}: {offset} != {length}')
    if any(needs):
        raise RuntimeError(f'Unfilled token route quotas: {needs}')
    return routes


def move_items_dist(items: list, sends: list[tuple[int, int, int]], device, backend: str) -> list:
    """Zero-disk P2P PyTree redistribution using 1 packed byte buffer per `(src, dst)` pair."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    comm_dev = device if backend == 'nccl' else 'cpu'
    local = []

    out_meta_by_dst = {dst: [] for dst in range(world_size) if dst != rank}
    out_bytes_by_dst = {dst: [] for dst in range(world_size) if dst != rank}

    for src, index, dst in sends:
        if src == rank:
            item = items[index]
            if dst == rank:
                local.append(item)
            else:
                leaves, spec = tree_flatten(item)
                meta_leaves = []
                for leaf in leaves:
                    if torch.is_tensor(leaf):
                        dt_name = _DTYPE_TO_NAME[leaf.dtype]
                        raw = leaf.detach().to(device=comm_dev).contiguous().view(torch.uint8).reshape(-1)
                        nbytes = int(raw.numel())
                        meta_leaves.append(('_T_', tuple(leaf.shape), dt_name, nbytes))
                        if nbytes > 0:
                            out_bytes_by_dst[dst].append(raw)
                    else:
                        meta_leaves.append(('_V_', leaf))
                out_meta_by_dst[dst].append((meta_leaves, spec))

    items.clear()
    all_out_meta = _all_gather_obj({dst: meta for dst, meta in out_meta_by_dst.items() if meta})

    send_bufs = {}
    for dst, chunks in out_bytes_by_dst.items():
        if chunks:
            send_bufs[dst] = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    del out_bytes_by_dst

    recv_specs = {}
    recv_bufs = {}
    for src in range(world_size):
        if src == rank:
            continue
        meta_from_src = all_out_meta[src].get(rank)
        if not meta_from_src:
            continue
        recv_specs[src] = meta_from_src
        total_bytes = sum(
            entry[3]
            for meta_leaves, _ in meta_from_src
            for entry in meta_leaves
            if entry[0] == '_T_'
        )
        if total_bytes > 0:
            recv_bufs[src] = torch.empty((total_bytes,), dtype=torch.uint8, device=comm_dev)

    if backend == 'nccl':
        p2p_ops = []
        for dst, buf in sorted(send_bufs.items()):
            p2p_ops.append(dist.P2POp(dist.isend, buf, dst))
        for src, buf in sorted(recv_bufs.items()):
            p2p_ops.append(dist.P2POp(dist.irecv, buf, src))
        if p2p_ops:
            reqs = dist.batch_isend_irecv(p2p_ops)
            for req in reqs:
                req.wait()
    else:
        reqs = []
        for dst, buf in sorted(send_bufs.items()):
            reqs.append(dist.isend(buf, dst))
        for src, buf in sorted(recv_bufs.items()):
            reqs.append(dist.irecv(buf, src))
        for req in reqs:
            req.wait()
    del send_bufs

    src_cursors = {src: [0, 0] for src in recv_specs}
    for src, _index, dst in sends:
        if dst == rank and src != rank:
            item_cursor, byte_offset = src_cursors[src]
            meta_leaves, spec = recv_specs[src][item_cursor]
            buf = recv_bufs.get(src)
            rebuilt_leaves = []
            for entry in meta_leaves:
                if entry[0] == '_T_':
                    _, shape, dt_name, nbytes = entry
                    dtype = _NAME_TO_DTYPE[dt_name]
                    if nbytes == 0:
                        t = torch.empty(shape, dtype=dtype, device='cpu')
                    else:
                        sl = buf.narrow(0, byte_offset, nbytes).clone()
                        t = sl.view(dtype).reshape(shape).cpu()
                        byte_offset += nbytes
                    rebuilt_leaves.append(t)
                else:
                    rebuilt_leaves.append(entry[1])
            src_cursors[src][0] = item_cursor + 1
            src_cursors[src][1] = byte_offset
            local.append(tree_unflatten(rebuilt_leaves, spec))

    del recv_bufs
    dist.barrier()
    return local


def balanced_sequences_dist(seq_items: list[dict], full: bool, device, backend: str) -> list[dict]:
    lengths = _all_gather_obj([mf._seq_len(it['x']) for it in seq_items])
    routes = attention_routes(lengths, full)
    sends = [(s, i, d) for (s, i), d in routes.items()]
    return move_items_dist(seq_items, sends, device, backend)


def balanced_ffn_dist(local_expert_chunks: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]], device, backend: str):
    """Redistribute concatenated `(expert_idx, xs, ys, ws)` chunks so every rank gets equal tokens."""
    rank = dist.get_rank()
    flat_pieces = [(int(e), xs, ys, ws) for e, xs, ys, ws in local_expert_chunks if len(xs) > 0]
    if not flat_pieces:
        merged_local = []
    elif len(flat_pieces) == 1:
        merged_local = flat_pieces
    else:
        # Concatenate per-rank while tracking per-token expert IDs so multiple experts on one rank split cleanly
        e_ids = torch.cat([torch.full((len(xs),), e, dtype=torch.int64) for e, xs, _, _ in flat_pieces], dim=0)
        xs_all = torch.cat([xs for _, xs, _, _ in flat_pieces], dim=0).contiguous()
        ys_all = torch.cat([ys for _, _, ys, _ in flat_pieces], dim=0).contiguous()
        ws_all = torch.cat([ws for _, _, _, ws in flat_pieces], dim=0).contiguous()
        merged_local = [(e_ids, xs_all, ys_all, ws_all)]

    local_len = int(merged_local[0][1].shape[0]) if merged_local else 0
    routes = token_routes(_all_gather_obj(local_len))
    if not routes:
        return []

    pieces = []
    sends = []
    counts = {}
    for src, dst, offset, n in routes:
        idx = counts.get(src, 0)
        counts[src] = idx + 1
        sends.append((src, idx, dst))
        if src == rank:
            tag_or_e, xs, ys, ws = merged_local[0]
            sub_tag = tag_or_e if isinstance(tag_or_e, int) else tag_or_e.narrow(0, offset, n).contiguous()
            pieces.append((
                sub_tag,
                xs.narrow(0, offset, n).contiguous(),
                ys.narrow(0, offset, n).contiguous(),
                ws.narrow(0, offset, n).contiguous(),
            ))
    del merged_local
    received = move_items_dist(pieces, sends, device, backend)

    unpacked = []
    for tag_or_e, xs, ys, ws in received:
        if isinstance(tag_or_e, int):
            unpacked.append((tag_or_e, xs, ys, ws))
        else:
            for uniq_e in torch.unique_consecutive(tag_or_e).tolist():
                mask = tag_or_e.eq(int(uniq_e))
                unpacked.append((int(uniq_e), xs[mask].contiguous(), ys[mask].contiguous(), ws[mask].contiguous()))
    return unpacked


@torch.no_grad()
def configure_fast_block_attention_dist(model, device, block, local_sample_cached) -> tuple[str, bool]:
    """Synchronized fast-attention & `attention_mask=None` equivalence check across all ranks."""
    block_name = block['name']
    block_mod = model.get_submodule(block_name)
    cache_attr = '_modulefit_fast_attn_state'
    cached_state = getattr(block_mod, cache_attr, None)
    if cached_state is not None:
        return cached_state

    branch = mf.attention_branch_name(block_mod)
    if branch not in {'self_attn', 'attn'}:
        state = ('none', True)
        setattr(block_mod, cache_attr, state)
        return state

    candidates = mf.preferred_fast_attn_candidates(device)
    chosen_impl = None
    chosen_fast_none = False
    vote_dev = device if str(device).startswith('cuda') else 'cpu'

    ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
    with ctx, mf.fast_runtime_context([device]):
        out_ref = None
        ref_norm = None
        if local_sample_cached is not None:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            ref_impl = (
                'smb_calibration_eager'
                if (block['family'] == 'language' and 'smb_calibration_eager' in ALL_ATTENTION_FUNCTIONS)
                else 'eager'
            )
            mf._set_block_attn_impl(block_mod, ref_impl)
            h_ref, kw_ref = mf.prepare_block_kwargs(model, block, local_sample_cached, device, fast_causal_none=False)
            out_ref = mf.output_tensor(block_mod(h_ref, **kw_ref)).float()
            ref_norm = out_ref.norm().clamp_min(1e-30)

        for cand in candidates:
            local_ok = 1
            if local_sample_cached is not None:
                try:
                    mf._set_block_attn_impl(block_mod, cand)
                    h_fast, kw_fast = mf.prepare_block_kwargs(model, block, local_sample_cached, device, fast_causal_none=True)
                    out_fast = mf.output_tensor(block_mod(h_fast, **kw_fast)).float()
                    if not bool(torch.isfinite(out_fast).all()):
                        local_ok = 0
                    else:
                        rel_diff = float(((out_fast - out_ref).norm() / ref_norm).cpu().item())
                        if rel_diff >= 5e-3:
                            local_ok = 0
                except Exception:
                    local_ok = 0
            ok_tensor = torch.tensor(local_ok, dtype=torch.int64, device=vote_dev)
            dist.all_reduce(ok_tensor, op=dist.ReduceOp.MIN)
            if int(ok_tensor.item()) == 1:
                chosen_impl = cand
                chosen_fast_none = True
                break

        if chosen_impl is None:
            configure_training_attention(block_mod)
            chosen_impl = RECOMPUTE_ATTN_IMPL
            chosen_fast_none = False
        else:
            mf._set_block_attn_impl(block_mod, chosen_impl)

    state = (chosen_impl, chosen_fast_none)
    setattr(block_mod, cache_attr, state)
    return state


@torch.no_grad()
def capture_student_entrances_dist(root, state, model, block, my_rows):
    out = {}
    for idx, row in enumerate(my_rows):
        out[row['id']] = adapter.capture(model, block['name'], engine.input_value(root, state, row))
        if (idx + 1) % 16 == 0 or idx + 1 == len(my_rows):
            event('prefix_captured', block=block['name'], rank=dist.get_rank(), done=idx + 1, total=len(my_rows))
    return out


@torch.no_grad()
def capture_teacher_entrances_dist(root, state, model, device, block, my_rows, roles, readers):
    role_to_reader = dict(zip(roles, readers[1:]))
    by_role = {}
    for row in my_rows:
        by_role.setdefault(row['role'], []).append(row)
    out = {}
    for role in roles:
        r_rows = by_role.get(role)
        if not r_rows:
            continue
        adapter.install_source(model, role_to_reader[role])
        for row in r_rows:
            out[row['id']] = adapter.capture(model, block['name'], engine.input_value(root, state, row))
        event('modulefit_teacher_entrance_captured', block=block['name'], role=role,
              rank=dist.get_rank(), samples=len(r_rows), device=str(device))
    return out


@torch.no_grad()
def step_teacher_block_dist(model, device, block, teacher_cached, my_rows, roles, readers):
    first_sample = teacher_cached[my_rows[0]['id']] if my_rows else None
    configure_fast_block_attention_dist(model, device, block, first_sample)

    role_to_reader = dict(zip(roles, readers[1:]))
    by_role = {}
    for row in my_rows:
        by_role.setdefault(row['role'], []).append(row)

    block_mod = model.get_submodule(block['name'])
    attn_mod = mf.attention_submodule(block_mod)
    mlp_mod = getattr(block_mod, 'mlp', None)
    a_out, m_out, b_out = {}, {}, {}

    ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
    with ctx, mf.fast_runtime_context([device]):
        for role in roles:
            r_rows = by_role.get(role)
            if not r_rows:
                continue
            adapter.install_source(model, role_to_reader[role], block['name'])
            slot = {}
            handles = []
            if attn_mod is not None:
                handles.append(attn_mod.register_forward_hook(
                    lambda _m, _a, out: slot.__setitem__('a', mf.output_tensor(out).detach())
                ))
            if mlp_mod is not None:
                handles.append(mlp_mod.register_forward_hook(
                    lambda _m, _a, out: slot.__setitem__('m', mf.output_tensor(out).detach())
                ))
            try:
                for row in r_rows:
                    rid = row['id']
                    slot.clear()
                    h, kw = mf.prepare_block_kwargs(model, block, teacher_cached[rid], device)
                    res = mf.output_tensor(block_mod(h, **kw)).detach()
                    finite(res, f"{block['name']} teacher block {rid}")
                    b_cpu = res.cpu()
                    if attn_mod is not None:
                        finite(slot['a'], f"{block['name']} teacher attn {rid}")
                        a_out[rid] = slot['a'].cpu()
                    if mlp_mod is not None:
                        finite(slot['m'], f"{block['name']} teacher mlp {rid}")
                        m_out[rid] = slot['m'].cpu()
                    else:
                        m_out[rid] = b_cpu
                    b_out[rid] = b_cpu
                    next_kw = {} if block['family'] == 'merger' else teacher_cached[rid]['kw']
                    teacher_cached[rid] = {'h': b_cpu, 'kw': next_kw}
            finally:
                for h_hook in handles:
                    h_hook.remove()
    return {'attn': a_out, 'mlp': m_out, 'block': b_out}


@torch.no_grad()
def eval_block_loss_dist(model, device, *, block, student_cached, block_targets, token_meta, my_rows, all_rows, roles):
    block_name = block['name']
    block_family = block['family']
    first_sample = student_cached[my_rows[0]['id']] if my_rows else None
    configure_fast_block_attention_dist(model, device, block, first_sample)

    num_experts = len(roles)
    role_to_idx = {r: i for i, r in enumerate(roles)}
    sample_counts = [sum(1 for r in all_rows if r['role'] == role) for role in roles]
    active_experts = [e for e, c in enumerate(sample_counts) if c > 0]
    comm_dev = device if str(device).startswith('cuda') else 'cpu'

    totals = torch.zeros(num_experts, dtype=torch.float64, device=comm_dev)
    ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
    with ctx, mf.fast_runtime_context([device]):
        block_s = model.get_submodule(block_name)
        for row in my_rows:
            rid = row['id']
            role = row['role']
            e = role_to_idx[role]
            h_s, kw_s = mf.prepare_block_kwargs(model, block, student_cached[rid], device)
            yt = block_targets[rid].to(device)
            n_tok = yt.reshape(-1, yt.shape[-1]).shape[0]
            w_tok = mf.sample_token_weights(block_family, rid, n_tok, token_meta)
            rel_w, _, _ = mf.relative_weights(yt, w_tok, block_name=block_name, role=role, sample_id=rid)
            out = mf.output_tensor(block_s(h_s, **kw_s))
            err = (out.float() - yt.float()).square().mean(dim=-1).reshape(-1) @ rel_w.to(device)
            totals[e] += err.detach().to(device=comm_dev, dtype=torch.float64)

    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    totals_cpu = totals.cpu()
    vals = [
        float(totals_cpu[e].item()) / float(sample_counts[e]) if sample_counts[e] > 0 else 0.0
        for e in range(num_experts)
    ]
    mean_val = sum(vals[e] for e in active_experts) / len(active_experts)
    return {'mean_loss': mean_val, 'experts': dict(zip(roles, vals))}


@torch.no_grad()
def fit_linear_hierarchical_dist(
    model,
    device,
    *,
    block,
    selected_keys,
    student_cached,
    token_meta,
    my_rows,
    all_rows,
    roles,
    readers,
    regmean_alpha,
):
    """Distributed multi-level closed-form Category-Balanced Native RegMean++ Linear alignment."""
    started = time.perf_counter()
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    comm_dev = device if str(device).startswith('cuda') else 'cpu'

    block_name = block['name']
    block_family = block['family']
    first_sample = student_cached[my_rows[0]['id']] if my_rows else None
    configure_fast_block_attention_dist(model, device, block, first_sample)

    block_s = model.get_submodule(block_name)
    levels = mf.linear_level_layout(block_s)
    layout = dict(levels)
    num_experts = len(roles)
    role_to_idx = {r: i for i, r in enumerate(roles)}
    sample_counts = [sum(1 for r in all_rows if r['role'] == role) for role in roles]
    active_experts = [e for e, c in enumerate(sample_counts) if c > 0]

    sublayer_reports = {}
    sublayer_curves = {}

    def _selected_sublayers(level_idx):
        if level_idx not in layout:
            return []
        chosen = []
        for sr in layout[level_idx]:
            if f'{block_name}.{sr}.weight' in selected_keys:
                mod = block_s.get_submodule(sr)
                if not isinstance(mod, torch.nn.Linear):
                    raise ValueError(f'Hierarchical linear stage requires nn.Linear at {block_name}.{sr}')
                chosen.append(sr)
        return chosen

    def _reduce_solve_install(level_idx, sub_rels, g_stack_local: torch.Tensor):
        if not sub_rels:
            return
        dist.all_reduce(g_stack_local, op=dist.ReduceOp.SUM)
        G_tot = [g_stack_local[e] for e in range(num_experts)]

        local_meta = {}
        for sub_idx, sr in enumerate(sub_rels):
            owner_rank = sub_idx % world_size
            p = block_s.get_submodule(sr).weight
            if rank == owner_rank:
                full_key = f'{block_name}.{sr}.weight'
                base_w = readers[0].get(full_key)
                exp_ws = [r.get(full_key) for r in readers[1:]]
                w_bf16, curve, meta = mf.solve_linear_catbal_regmeanpp(
                    p.detach().cpu(),
                    base_w,
                    exp_ws,
                    G_tot,
                    sample_counts=sample_counts,
                    roles=roles,
                    alpha=regmean_alpha,
                    device=device,
                    label=f'{block_name}.{sr}',
                )
                p.copy_(w_bf16.to(device=p.device, dtype=p.dtype))
                local_meta[sr] = (curve, meta)
            if comm_dev == 'cpu':
                bcast_buf = p.detach().cpu().contiguous()
                dist.broadcast(bcast_buf, src=owner_rank)
                if rank != owner_rank:
                    p.copy_(bcast_buf.to(device=p.device, dtype=p.dtype))
            else:
                dist.broadcast(p.data, src=owner_rank)

        gathered_meta = _all_gather_obj(local_meta)
        merged_meta = {}
        for part in gathered_meta:
            merged_meta.update(part)

        for sr in sub_rels:
            curve, meta = merged_meta[sr]
            sublayer_reports[sr] = {
                'level': level_idx,
                'initial_mean_loss': curve[0]['mean_loss'],
                'final_mean_loss': curve[-1]['mean_loss'],
                'curve': curve,
                **meta,
            }
            sublayer_curves[sr] = curve
            if rank == 0:
                event(
                    'modulefit_linear_sublayer',
                    block=block_name,
                    level=level_idx,
                    sublayer=sr,
                    solver=mf.CATBAL_SOLVER,
                    regmean_alpha=regmean_alpha,
                    kkt_rel_residual=meta['kkt_rel_residual'],
                    dead_dims=meta['dead_dims'],
                    initial_mean_loss=curve[0]['mean_loss'],
                    final_mean_loss=curve[-1]['mean_loss'],
                )

    ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
    with ctx, mf.fast_runtime_context([device]):
        # ---------------- LEVEL 1 ----------------
        l1_subs = _selected_sublayers(1)
        if l1_subs:
            d_in = block_s.get_submodule(l1_subs[0]).weight.shape[1]
            g_stack = torch.zeros((num_experts, d_in, d_in), dtype=torch.float64, device=comm_dev)
            if hasattr(block_s, 'input_layernorm') or hasattr(block_s, 'norm1'):
                norm_mod = block_s.input_layernorm if hasattr(block_s, 'input_layernorm') else block_s.norm1
                for row in my_rows:
                    rid = row['id']
                    e = role_to_idx[row['role']]
                    xs1 = norm_mod(student_cached[rid]['h'].to(device))
                    n_tok = xs1.reshape(-1, xs1.shape[-1]).shape[0]
                    w_tok = mf.sample_token_weights(block_family, rid, n_tok, token_meta)
                    mf.accumulate_catbal_gram(g_stack[e], xs1.to(comm_dev), w_tok)
            else:
                slot = {}

                def _pre_l1(_mod, args):
                    slot['x1'] = args[0].detach()
                    raise mf._StopSubmodule()

                handle = block_s.get_submodule(l1_subs[0]).register_forward_pre_hook(_pre_l1)
                try:
                    for row in my_rows:
                        rid = row['id']
                        e = role_to_idx[row['role']]
                        slot.clear()
                        h_s, kw_s = mf.prepare_block_kwargs(model, block, student_cached[rid], device)
                        try:
                            block_s(h_s, **kw_s)
                        except mf._StopSubmodule:
                            pass
                        xs1 = slot['x1']
                        n_tok = xs1.reshape(-1, xs1.shape[-1]).shape[0]
                        w_tok = mf.sample_token_weights(block_family, rid, n_tok, token_meta)
                        mf.accumulate_catbal_gram(g_stack[e], xs1.to(comm_dev), w_tok)
                finally:
                    handle.remove()
            _reduce_solve_install(1, l1_subs, g_stack)
            del g_stack

        # ---------------- LEVEL 2 ----------------
        l2_subs = _selected_sublayers(2)
        if l2_subs:
            l2_sr = l2_subs[0]
            l2_mod = block_s.get_submodule(l2_sr)
            d_in = l2_mod.weight.shape[1]
            g_stack = torch.zeros((num_experts, d_in, d_in), dtype=torch.float64, device=comm_dev)
            slot = {}

            def _pre_l2(_mod, args):
                slot['x2'] = args[0].detach()
                raise mf._StopSubmodule()

            handle = l2_mod.register_forward_pre_hook(_pre_l2)
            try:
                for row in my_rows:
                    rid = row['id']
                    e = role_to_idx[row['role']]
                    slot.clear()
                    h_s, kw_s = mf.prepare_block_kwargs(model, block, student_cached[rid], device)
                    try:
                        block_s(h_s, **kw_s)
                    except mf._StopSubmodule:
                        pass
                    xs2 = slot['x2']
                    n_tok = xs2.reshape(-1, xs2.shape[-1]).shape[0]
                    w_tok = mf.sample_token_weights(block_family, rid, n_tok, token_meta)
                    mf.accumulate_catbal_gram(g_stack[e], xs2.to(comm_dev), w_tok)
            finally:
                handle.remove()
            _reduce_solve_install(2, l2_subs, g_stack)
            del g_stack

        # ---------------- LEVEL 3 ----------------
        l3_subs = _selected_sublayers(3)
        l4_subs = _selected_sublayers(4)
        xs3_local = {}
        if l3_subs or l4_subs:
            keep_xs3 = bool(l4_subs)
            g_stack = None
            if l3_subs:
                d_in = block_s.get_submodule(l3_subs[0]).weight.shape[1]
                g_stack = torch.zeros((num_experts, d_in, d_in), dtype=torch.float64, device=comm_dev)
            slot = {}

            def _pre_mlp(_mod, args, kwargs):
                slot['x3'] = (args[0] if args else kwargs['hidden_states']).detach()
                raise mf._StopSubmodule()

            handle = block_s.mlp.register_forward_pre_hook(_pre_mlp, with_kwargs=True)
            try:
                for row in my_rows:
                    rid = row['id']
                    e = role_to_idx[row['role']]
                    slot.clear()
                    h_s, kw_s = mf.prepare_block_kwargs(model, block, student_cached[rid], device)
                    try:
                        block_s(h_s, **kw_s)
                    except mf._StopSubmodule:
                        pass
                    xs3 = slot['x3']
                    if keep_xs3:
                        xs3_local[rid] = xs3.cpu()
                    if g_stack is not None:
                        n_tok = xs3.reshape(-1, xs3.shape[-1]).shape[0]
                        w_tok = mf.sample_token_weights(block_family, rid, n_tok, token_meta)
                        mf.accumulate_catbal_gram(g_stack[e], xs3.to(comm_dev), w_tok)
            finally:
                handle.remove()
            if l3_subs:
                _reduce_solve_install(3, l3_subs, g_stack)
            del g_stack

        # ---------------- LEVEL 4 ----------------
        if l4_subs:
            l4_sr = l4_subs[0]
            l4_mod = block_s.get_submodule(l4_sr)
            d_in = l4_mod.weight.shape[1]
            g_stack = torch.zeros((num_experts, d_in, d_in), dtype=torch.float64, device=comm_dev)
            slot = {}

            def _pre_l4(_mod, args):
                slot['x4'] = args[0].detach()
                raise mf._StopSubmodule()

            handle = l4_mod.register_forward_pre_hook(_pre_l4)
            try:
                for row in my_rows:
                    rid = row['id']
                    e = role_to_idx[row['role']]
                    slot.clear()
                    try:
                        block_s.mlp(xs3_local[rid].to(device))
                    except mf._StopSubmodule:
                        pass
                    xs4 = slot['x4']
                    n_tok = xs4.reshape(-1, xs4.shape[-1]).shape[0]
                    w_tok = mf.sample_token_weights(block_family, rid, n_tok, token_meta)
                    mf.accumulate_catbal_gram(g_stack[e], xs4.to(comm_dev), w_tok)
            finally:
                handle.remove()
            _reduce_solve_install(4, l4_subs, g_stack)
            del g_stack
        del xs3_local

    if not sublayer_reports:
        return {'stage': 'linear', 'skipped': 'no_selected_2d_parameters'}

    sub_keys = list(sublayer_curves.keys())
    num_sub = len(sub_keys)
    agg_curve = []
    for step in (0, 1):
        exp_avg = {
            role: sum(sublayer_curves[sk][step]['experts'][role] for sk in sub_keys) / num_sub
            for role in roles
        }
        mean_val = sum(exp_avg[roles[e]] for e in active_experts) / len(active_experts)
        entry = {'step': step, 'lr': None, 'mean_loss': mean_val, 'experts': exp_avg}
        agg_curve.append(entry)
        if rank == 0:
            event('modulefit_step', block=block_name, stage='linear', **entry)

    return {
        'stage': 'linear',
        'mode': f'hierarchical_{len(levels)}_level_catbal_regmeanpp',
        'solver': mf.CATBAL_SOLVER,
        'objective': mf.CATBAL_OBJECTIVE,
        'regmean_alpha': float(regmean_alpha),
        'rhs_mode': 'student_gram',
        'parameter_count': num_sub,
        'initial_mean_loss': agg_curve[0]['mean_loss'],
        'final_mean_loss': agg_curve[-1]['mean_loss'],
        'seconds': time.perf_counter() - started,
        'curve': agg_curve,
        'sublayers': sublayer_reports,
    }


@torch.no_grad()
def _capture_local_submodule_inputs(model, device, block, submodule_rel, student_cached, my_rows):
    if not my_rows:
        return {}
    block_mod = model.get_submodule(block['name'])
    target_mod = block_mod.get_submodule(submodule_rel)
    slot = {}

    def _pre_hook(mod, args, kwargs):
        kw = dict(kwargs)
        if len(args) > 1:
            bound = dict(inspect.signature(mod.forward).bind(*args, **kw).arguments)
            bound.update(bound.pop('kwargs', {}))
            first_key = 'hidden_states' if 'hidden_states' in bound else next(iter(bound))
            x = bound.pop(first_key)
            kw = bound
        else:
            x = args[0] if args else kw.pop('hidden_states')
        slot['x'] = x.detach().cpu()
        slot['kw'] = adapter.tree_to(kw, 'cpu')
        raise mf._StopSubmodule()

    handle = target_mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    out = {}
    ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
    try:
        with ctx, mf.fast_runtime_context([device]):
            for row in my_rows:
                rid = row['id']
                slot.clear()
                h, kw = mf.prepare_block_kwargs(model, block, student_cached[rid], device)
                try:
                    block_mod(h, **kw)
                except mf._StopSubmodule:
                    pass
                if 'x' not in slot:
                    raise RuntimeError(f"Submodule {block['name']}.{submodule_rel} did not execute for {rid}")
                out[rid] = (slot['x'], slot['kw'])
    finally:
        handle.remove()
    return out


def fit_stage_dist(
    model,
    device,
    *,
    block_name,
    submodule_path,
    selected_keys,
    stage_name,
    local_payload,
    roles,
    sample_counts,
    steps,
    initial_lr,
    decay_every,
    multiplier,
    token_chunk,
    pack_target_tokens,
    pack_max_seqs,
    custom_module=None,
):
    """Distributed multi-process optimization of `submodule_path` with single flat `all_reduce` & fused Adam."""
    rank = dist.get_rank()
    comm_dev = device if str(device).startswith('cuda') else 'cpu'
    num_experts = len(roles)
    active_experts = [e for e, c in enumerate(sample_counts) if c > 0]
    if not active_experts:
        raise ValueError(f'At least one expert requires >= 1 calibration sample ({sample_counts})')
    num_active = len(active_experts)
    sequence_mode = stage_name != 'ffn'

    mod = custom_module if custom_module is not None else model.get_submodule(submodule_path)
    p_dict = {
        k: p for k, p in mod.named_parameters()
        if p.ndim == 2 and f'{submodule_path}.{k}' in selected_keys
    }
    param_names = list(p_dict.keys())
    if not param_names:
        return {'stage': stage_name, 'skipped': 'no_selected_2d_parameters'}

    param_list = [p_dict[k] for k in param_names]
    param_tuple = tuple(param_list)
    master_list = [
        torch.nn.Parameter(p.detach().to(device=device, dtype=torch.float32).clone())
        for p in param_list
    ]
    adam = torch.optim.Adam(master_list, lr=initial_lr, foreach=True)

    total_numel = sum(m.numel() for m in master_list)
    grad_flat = torch.zeros((total_numel,), dtype=torch.float32, device=device)
    grad_views = []
    offset = 0
    for m_p in master_list:
        n_el = m_p.numel()
        grad_views.append(grad_flat.narrow(0, offset, n_el).view_as(m_p))
        offset += n_el

    scales = [1.0 / (num_active * float(c)) if c > 0 else 0.0 for c in sample_counts]

    ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
    with ctx, mf.fast_runtime_context([device]):
        if sequence_mode:
            device_payloads, fast_block_mode = mf.build_packed_sequence_groups(
                mod,
                local_payload,
                scales,
                stage_name=stage_name,
                submodule_path=submodule_path,
                selected_keys=selected_keys,
                device=device,
                pack_target_tokens=pack_target_tokens,
                pack_max_seqs=pack_max_seqs,
            )
        else:
            device_payloads = mf._move_ffn_bucket(local_payload, device)
            fast_block_mode = None

        for p in param_list:
            p.requires_grad_(True)

        curve = []
        started = time.perf_counter()
        try:
            for step in range(steps + 1):
                train = step < steps
                lr = mf.update_lr(initial_lr, step, decay_every, multiplier) if train else None

                totals = mf.eval_packed_or_ffn_shard(
                    mod,
                    param_tuple,
                    grad_flat if train else None,
                    grad_views if train else None,
                    device_payloads,
                    scales,
                    num_experts,
                    sequence_mode=sequence_mode,
                    fast_block_mode=fast_block_mode,
                    token_chunk=token_chunk,
                    train=train,
                    device=device,
                )
                totals_comm = totals.to(device=comm_dev, dtype=torch.float64)
                dist.all_reduce(totals_comm, op=dist.ReduceOp.SUM)
                totals_cpu = totals_comm.cpu()
                vals = [
                    float(totals_cpu[e].item()) / float(sample_counts[e]) if sample_counts[e] > 0 else 0.0
                    for e in range(num_experts)
                ]
                if not all(math.isfinite(x) for x in vals):
                    raise FloatingPointError(f'Non-finite ModuleFit {stage_name} loss in {block_name} at step {step}: {vals}')
                mean_val = sum(vals[e] for e in active_experts) / num_active

                if step in (0, 1, steps) or step % 25 == 0:
                    entry = {
                        'step': step,
                        'lr': lr,
                        'mean_loss': mean_val,
                        'experts': dict(zip(roles, vals)),
                    }
                    curve.append(entry)
                    if rank == 0:
                        event('modulefit_step', block=block_name, stage=stage_name, **entry)

                if train:
                    if comm_dev == 'cpu':
                        gf_cpu = grad_flat.cpu()
                        dist.all_reduce(gf_cpu, op=dist.ReduceOp.SUM)
                        grad_flat.copy_(gf_cpu)
                    else:
                        dist.all_reduce(grad_flat, op=dist.ReduceOp.SUM)
                    if not bool(torch.isfinite(grad_flat).all()):
                        raise FloatingPointError(f'Non-finite ModuleFit {stage_name} gradient in {block_name} at step {step}')
                    for group in adam.param_groups:
                        group['lr'] = lr
                    for m_p, gv in zip(master_list, grad_views):
                        m_p.grad = gv
                    adam.step()
                    for m_p in master_list:
                        m_p.grad = None
                    with torch.no_grad():
                        torch._foreach_copy_(param_list, master_list)

            # Guarantee bit-exact parameter agreement across all ranks at stage completion
            with torch.no_grad():
                for p in param_list:
                    if comm_dev == 'cpu':
                        b_cpu = p.detach().cpu().contiguous()
                        dist.broadcast(b_cpu, src=0)
                        if rank != 0:
                            p.copy_(b_cpu.to(device=p.device, dtype=p.dtype))
                    else:
                        dist.broadcast(p.data, src=0)
        finally:
            for p in param_list:
                p.requires_grad_(False)
            del device_payloads, grad_flat, grad_views

    return {
        'stage': stage_name,
        'objective': mf.OBJECTIVE,
        'steps': steps,
        'initial_lr': initial_lr,
        'lr_decay_every': decay_every,
        'lr_multiplier': multiplier,
        'parameter_count': len(param_names),
        'initial_mean_loss': curve[0]['mean_loss'],
        'final_mean_loss': curve[-1]['mean_loss'],
        'seconds': time.perf_counter() - started,
        'curve': curve,
    }


def refine_block_dist(
    model,
    device,
    backend: str,
    *,
    block,
    student_cached,
    teacher_targets,
    token_meta,
    my_rows,
    all_rows,
    roles,
    mf_cfg,
    regmean_alpha,
    readers,
):
    """Distributed 4-stage hierarchical refinement of `block` across `torch.distributed` ranks."""
    rank = dist.get_rank()
    attn_targets = teacher_targets['attn']
    mlp_targets = teacher_targets['mlp']
    block_targets = teacher_targets['block']

    block_name = block['name']
    block_family = block['family']
    first_sample = student_cached[my_rows[0]['id']] if my_rows else None
    configure_fast_block_attention_dist(model, device, block, first_sample)

    block_mod = model.get_submodule(block_name)
    branch = mf.attention_branch_name(block_mod)
    full = branch in {'self_attn', 'attn'}
    selected_keys = set(block['linear_keys'])
    role_to_idx = {r: i for i, r in enumerate(roles)}
    sample_counts = [sum(1 for r in all_rows if r['role'] == role) for role in roles]
    steps = mf_cfg['steps']
    stages = list(mf_cfg['stages'])
    pack_target_tokens = mf_cfg.get('pack_target_tokens', mf.DEFAULT_PACK_TARGET_TOKENS)
    pack_max_seqs = mf_cfg.get('pack_max_seqs', mf.DEFAULT_PACK_MAX_SEQS)
    stage_reports = {}

    has_linear = 'linear' in stages
    has_comp = (('attention' in stages and branch is not None) or ('ffn' in stages))
    has_block = 'block' in stages

    prog_before = eval_block_loss_dist(
        model, device,
        block=block, student_cached=student_cached, block_targets=block_targets,
        token_meta=token_meta, my_rows=my_rows, all_rows=all_rows, roles=roles,
    )
    prog_after_linear = None
    prog_after_attn_ffn = None
    prog_after_block = None

    for stage_name in stages:
        if stage_name == 'linear':
            stage_reports['linear'] = fit_linear_hierarchical_dist(
                model, device,
                block=block,
                selected_keys=selected_keys,
                student_cached=student_cached,
                token_meta=token_meta,
                my_rows=my_rows,
                all_rows=all_rows,
                roles=roles,
                readers=readers,
                regmean_alpha=regmean_alpha,
            )
            if has_comp or not has_block:
                prog_after_linear = eval_block_loss_dist(
                    model, device,
                    block=block, student_cached=student_cached, block_targets=block_targets,
                    token_meta=token_meta, my_rows=my_rows, all_rows=all_rows, roles=roles,
                )

        elif stage_name == 'attention':
            if branch is None:
                stage_reports['attention'] = {'stage': 'attention', 'skipped': 'no_attention_submodule'}
                continue
            captured = _capture_local_submodule_inputs(model, device, block, branch, student_cached, my_rows)
            local_seq_items = []
            for row in my_rows:
                rid = row['id']
                x_cpu, kw_cpu = captured[rid]
                y_cpu = attn_targets[rid]
                n_tok = y_cpu.reshape(-1, y_cpu.shape[-1]).shape[0]
                w_tok = mf.sample_token_weights(block_family, rid, n_tok, token_meta)
                rel_w, _, _ = mf.relative_weights(y_cpu, w_tok, block_name=block_name, role=row['role'], sample_id=rid)
                local_seq_items.append({
                    'expert': role_to_idx[row['role']],
                    'x': x_cpu,
                    'kw': kw_cpu,
                    'y': y_cpu,
                    'w': rel_w,
                })
            del captured
            balanced_items = balanced_sequences_dist(local_seq_items, full=full, device=device, backend=backend)
            stage_reports['attention'] = fit_stage_dist(
                model, device,
                block_name=block_name,
                submodule_path=f'{block_name}.{branch}',
                selected_keys=selected_keys,
                stage_name='attention',
                local_payload=balanced_items,
                roles=roles,
                sample_counts=sample_counts,
                steps=steps,
                initial_lr=mf_cfg['lr'],
                decay_every=mf_cfg['lr_decay_every'],
                multiplier=mf_cfg['lr_multiplier'],
                token_chunk=mf_cfg['token_chunk'],
                pack_target_tokens=pack_target_tokens,
                pack_max_seqs=pack_max_seqs,
            )
            del balanced_items

        elif stage_name == 'ffn':
            is_merger = (block_family == 'merger')
            cap_rel = 'linear_fc1' if is_merger else 'mlp'
            captured = _capture_local_submodule_inputs(model, device, block, cap_rel, student_cached, my_rows)
            local_chunks = []
            for e_idx, role in enumerate(roles):
                r_rows = [r for r in my_rows if r['role'] == role]
                if not r_rows:
                    continue
                xs_l, ys_l, ws_l = [], [], []
                for row in r_rows:
                    rid = row['id']
                    x_cpu, _ = captured[rid]
                    y_cpu = mlp_targets[rid]
                    x_2d = x_cpu.reshape(-1, x_cpu.shape[-1])
                    y_2d = y_cpu.reshape(-1, y_cpu.shape[-1])
                    w_tok = mf.sample_token_weights(block_family, rid, y_2d.shape[0], token_meta)
                    rel_w, _, _ = mf.relative_weights(y_2d, w_tok, block_name=block_name, role=role, sample_id=rid)
                    xs_l.append(x_2d)
                    ys_l.append(y_2d)
                    ws_l.append(rel_w)
                local_chunks.append((
                    e_idx,
                    torch.cat(xs_l, dim=0).contiguous(),
                    torch.cat(ys_l, dim=0).contiguous(),
                    torch.cat(ws_l, dim=0).contiguous(),
                ))
            del captured
            balanced_chunks = balanced_ffn_dist(local_chunks, device=device, backend=backend)
            custom_mod = mf._MergerFFN(model.get_submodule(block_name)) if is_merger else None
            sub_path = block_name if is_merger else f'{block_name}.mlp'
            stage_reports['ffn'] = fit_stage_dist(
                model, device,
                block_name=block_name,
                submodule_path=sub_path,
                selected_keys=selected_keys,
                stage_name='ffn',
                local_payload=balanced_chunks,
                roles=roles,
                sample_counts=sample_counts,
                steps=steps,
                initial_lr=mf_cfg['lr'],
                decay_every=mf_cfg['lr_decay_every'],
                multiplier=mf_cfg['lr_multiplier'],
                token_chunk=mf_cfg['token_chunk'],
                pack_target_tokens=pack_target_tokens,
                pack_max_seqs=pack_max_seqs,
                custom_module=custom_mod,
            )
            del balanced_chunks

        elif stage_name == 'block':
            local_seq_items = []
            for row in my_rows:
                rid = row['id']
                h_cpu, kw_cpu = mf.prepare_block_kwargs(model, block, student_cached[rid], 'cpu')
                y_cpu = block_targets[rid]
                n_tok = y_cpu.reshape(-1, y_cpu.shape[-1]).shape[0]
                w_tok = mf.sample_token_weights(block_family, rid, n_tok, token_meta)
                rel_w, _, _ = mf.relative_weights(y_cpu, w_tok, block_name=block_name, role=row['role'], sample_id=rid)
                local_seq_items.append({
                    'expert': role_to_idx[row['role']],
                    'x': h_cpu,
                    'kw': kw_cpu,
                    'y': y_cpu,
                    'w': rel_w,
                })
            balanced_items = balanced_sequences_dist(local_seq_items, full=full, device=device, backend=backend)
            blk_rep = fit_stage_dist(
                model, device,
                block_name=block_name,
                submodule_path=block_name,
                selected_keys=selected_keys,
                stage_name='block',
                local_payload=balanced_items,
                roles=roles,
                sample_counts=sample_counts,
                steps=steps,
                initial_lr=mf_cfg['block_lr'],
                decay_every=mf_cfg['lr_decay_every'],
                multiplier=mf_cfg['lr_multiplier'],
                token_chunk=mf_cfg['token_chunk'],
                pack_target_tokens=pack_target_tokens,
                pack_max_seqs=pack_max_seqs,
            )
            stage_reports['block'] = blk_rep
            if 'curve' in blk_rep and blk_rep['curve']:
                c0 = blk_rep['curve'][0]
                c_end = blk_rep['curve'][-1]
                if has_comp:
                    prog_after_attn_ffn = {'mean_loss': c0['mean_loss'], 'experts': c0['experts']}
                elif has_linear and prog_after_linear is None:
                    prog_after_linear = {'mean_loss': c0['mean_loss'], 'experts': c0['experts']}
                prog_after_block = {'mean_loss': c_end['mean_loss'], 'experts': c_end['experts']}
            del balanced_items

    if has_comp and not has_block:
        prog_after_attn_ffn = eval_block_loss_dist(
            model, device,
            block=block, student_cached=student_cached, block_targets=block_targets,
            token_meta=token_meta, my_rows=my_rows, all_rows=all_rows, roles=roles,
        )

    checkpoints = [p['mean_loss'] for p in (prog_before, prog_after_linear, prog_after_attn_ffn, prog_after_block) if p is not None]
    monotonic_down = all(b <= a for a, b in zip(checkpoints, checkpoints[1:]))
    stage_reports['block_progression'] = {
        'before_opt': prog_before,
        'after_linear': prog_after_linear,
        'after_attn_ffn': prog_after_attn_ffn,
        'after_block': prog_after_block,
        'monotonic_down': monotonic_down,
    }
    if rank == 0:
        event(
            'modulefit_block_progression',
            block=block_name,
            before_opt=prog_before['mean_loss'],
            after_linear=prog_after_linear['mean_loss'] if prog_after_linear is not None else None,
            after_attn_ffn=prog_after_attn_ffn['mean_loss'] if prog_after_attn_ffn is not None else None,
            after_block=prog_after_block['mean_loss'] if prog_after_block is not None else None,
            monotonic_down=monotonic_down,
        )

    final_params = dict(model.named_parameters())
    final_values = {
        key: finite(final_params[key].detach().to(device='cpu', dtype=torch.bfloat16).contiguous(), key)
        for key in block['linear_keys']
    }
    return final_values, stage_reports


@torch.no_grad()
def solve_table_block_dist(root, state, model, device, block, student_cached, my_rows, all_rows, roles, readers, token_meta):
    """Distributed table block solver (`equal_expert_mean` for `embed_tokens`, distributed CatBal Gram for `lm_head`)."""
    rank = dist.get_rank()
    comm_dev = device if str(device).startswith('cuda') else 'cpu'
    scope_policy = state['config'].get('parameter_scope_policy') or preset('with-vision', state['method'])
    expert_mean_set = set(scope_policy.get('expert_mean_keys', ()))
    key = block['linear_keys'][0]

    b_roles, b_readers = engine.block_sources(state, block, readers)
    if len(block['linear_keys']) == 1 and key in expert_mean_set:
        if rank == 0:
            ordered = sorted(zip(b_roles, b_readers[1:]))
            val = equal_embedding_mean(r.get(key) for _, r in ordered)
            return {key: val}, {key: {'rule': 'equal_expert_mean'}}
        return None, None
    if len(b_roles) == 1:
        if rank == 0:
            return engine.table_block(root, state, model, block, all_rows, readers, cached=None)
        return None, None

    if key == HEAD and student_cached is not None:
        started = time.perf_counter()
        num_experts = len(roles)
        role_to_idx = {r: i for i, r in enumerate(roles)}
        sample_counts = [sum(1 for r in all_rows if r['role'] == role) for role in roles]
        d_hidden = readers[0].specs[key]['shape'][1]
        g_stack = torch.zeros((num_experts, d_hidden, d_hidden), dtype=torch.float64, device=comm_dev)
        settings = state['config']['settings']
        spec_ids = None
        image_id = getattr(model.config, 'image_token_id', None)

        lm_mod, _ = adapter._language_model_and_prefix(model)
        final_norm = getattr(lm_mod, 'hyper_connection_mixer', None) or getattr(lm_mod, 'norm')
        ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
        with ctx:
            for row in my_rows:
                rid = row['id']
                e = role_to_idx[row['role']]
                hidden = final_norm(student_cached[rid]['h'].to(device))
                tail = settings.get('gram_tail_tokens') if not row.get('images') else None
                if tail and int(hidden.shape[1]) > tail:
                    hidden = hidden[:, -tail:]
                    if spec_ids is None:
                        spec_ids = mf.special_token_ids(state['config']['base_path'], model.config)
                    ids = engine.input_value(root, state, row)['input_ids'][0][-tail:]
                    w_tok, _ = mf.group_weights(ids, image_id, spec_ids)
                else:
                    w_tok = token_meta[rid]['weights']
                mf.accumulate_catbal_gram(g_stack[e], hidden.to(comm_dev), w_tok)

        dist.all_reduce(g_stack, op=dist.ReduceOp.SUM)
        stats_ready = time.perf_counter()
        if rank == 0:
            grams = [
                (0.5 * (g_stack[e] + g_stack[e].T) / max(1, sample_counts[e])).cpu()
                for e in range(num_experts)
            ]
            weights = [r.get(key) for r in readers[1:]]
            base_head = readers[0].get(key)
            value = head_solve(weights, grams, settings['regmean_alpha'], device, base=base_head)
            meta = {
                'counts': sample_counts,
                'stats_seconds': stats_ready - started,
                'load_and_solve_seconds': time.perf_counter() - stats_ready,
                'gram_mode': 'catbal_prompt_class_equal',
            }
            return {key: value.to(device='cpu', dtype=torch.bfloat16).contiguous()}, {key: meta}
        return None, None

    # Fallback for any other table block (e.g., visual pos_embed): rank 0 solves and stores
    if rank == 0:
        return engine.table_block(root, state, model, block, all_rows, readers, cached=None)
    return None, None


@torch.no_grad()
def _replay_local_rows(model, device, block, student_cached, my_rows):
    if not my_rows:
        return {}
    block_mod = model.get_submodule(block['name'])
    out = {}
    ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
    with ctx, mf.fast_runtime_context([device]):
        for row in my_rows:
            rid = row['id']
            h, kw = mf.prepare_block_kwargs(model, block, student_cached[rid], device)
            res = mf.output_tensor(block_mod(h, **kw)).detach()
            finite(res, f"{block['name']} student replay {rid}")
            next_kw = {} if block['family'] == 'merger' else student_cached[rid]['kw']
            out[rid] = {'h': res.cpu(), 'kw': next_kw}
    return out


def run_distributed_blocks(root: Path, state: dict, model, device: str, backend: str, readers, limit: int | None) -> bool:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    all_samples = state['samples']
    roles = [e['role'] for e in state['config']['experts']]
    scope_policy = state['config'].get('parameter_scope_policy')
    mf_cfg = mf.resolve_settings(state['config']['settings'], scope_policy)
    token_meta = mf.build_token_metadata(
        all_samples,
        lambda r: engine.input_value(root, state, r),
        state['config']['base_path'],
        model.config,
    )

    vis_readers = engine.visual_fallback_readers(state, readers)
    adapter.install_fallbacks(model, state['scope'], readers, include_operator=True, visual_readers=vis_readers)

    comm_dev = device if str(device).startswith('cuda') else 'cpu'
    first = 0
    if rank == 0:
        for idx_b, blk in enumerate(state['blocks']):
            if engine.checked_block(root, state, blk) is None:
                first = idx_b
                break
            first = idx_b + 1
        if any(engine.checked_block(root, state, b) is not None for b in state['blocks'][first:]):
            raise ValueError('noncontiguous ModuleFit block receipts')
    first_tensor = torch.tensor(first, dtype=torch.int64, device=comm_dev)
    dist.broadcast(first_tensor, src=0)
    first = int(first_tensor.item())

    committed_values: dict[int, dict[str, torch.Tensor]] = {}
    for idx_b, pb in enumerate(state['blocks'][:first]):
        got_prev = engine.checked_block(root, state, pb) if rank == 0 else None
        prev_vals = {}
        for p_key in pb['linear_keys']:
            p_shape = tuple(readers[0].specs[p_key]['shape'])
            if rank == 0:
                b_ten = got_prev[0][p_key].to(device=comm_dev, dtype=torch.bfloat16).contiguous()
            else:
                b_ten = torch.empty(p_shape, dtype=torch.bfloat16, device=comm_dev)
            dist.broadcast(b_ten, src=0)
            prev_vals[p_key] = b_ten.cpu()
        adapter.install_values(model, prev_vals)
        committed_values[idx_b] = prev_vals
        if rank == 0:
            event('block_reused', block=pb['name'], distributed=True)
    if first > 0:
        mf.configure_fast_prefix_attention(model, device, state['blocks'][:first], scope_policy)
    dist.barrier()

    student_cached = None
    teacher_cached = None
    cached_row_ids = None
    teacher_family = None
    my_rows = None
    completed = 0

    for i in range(first, len(state['blocks'])):
        block = state['blocks'][i]
        b_roles, b_readers = engine.block_sources(state, block, readers)
        raw_b_rows = engine.calibration_rows(all_samples, block, state['method'])
        block_rows = [r for r in raw_b_rows if r['role'] in set(b_roles)]
        block_row_ids = tuple(r['id'] for r in block_rows)

        if block.get('table'):
            if cached_row_ids != block_row_ids:
                owners = assign_sample_owners(block_rows, b_roles, token_meta, world_size)
                my_rows = [r for r in block_rows if owners[r['id']] == rank]
            vals, metrics = solve_table_block_dist(
                root, state, model, device, block,
                student_cached if cached_row_ids == block_row_ids else None,
                my_rows, block_rows, b_roles, readers, token_meta,
            )
            if rank == 0:
                engine.store_block(root, state, block, vals, metrics)
            tbl_values = {}
            for t_key in block['linear_keys']:
                t_shape = tuple(readers[0].specs[t_key]['shape'])
                if rank == 0:
                    b_ten = vals[t_key].to(device=comm_dev, dtype=torch.bfloat16).contiguous()
                else:
                    b_ten = torch.empty(t_shape, dtype=torch.bfloat16, device=comm_dev)
                dist.broadcast(b_ten, src=0)
                tbl_values[t_key] = b_ten.cpu()
            adapter.install_values(model, tbl_values)
            committed_values[i] = tbl_values
            del vals
            student_cached = None
            teacher_cached = None
            cached_row_ids = None
            teacher_family = None
            dist.barrier()
            completed += 1
            if limit is not None and completed >= limit:
                return False
            continue

        if block['family'] in engine.VISUAL and len(b_roles) == 1:
            vals, metrics = (engine.single_donor_block(block, b_roles, b_readers, block_rows)
                             if rank == 0 else (None, None))
            if rank == 0:
                engine.store_block(root, state, block, vals, metrics)
            donor_values = {}
            for d_key in block['linear_keys']:
                d_shape = tuple(readers[0].specs[d_key]['shape'])
                if rank == 0:
                    b_ten = vals[d_key].to(device=comm_dev, dtype=torch.bfloat16).contiguous()
                else:
                    b_ten = torch.empty(d_shape, dtype=torch.bfloat16, device=comm_dev)
                dist.broadcast(b_ten, src=0)
                donor_values[d_key] = b_ten.cpu()
            adapter.install_fallbacks(model, state['scope'], readers, prefix=block['name'], visual_readers=vis_readers)
            adapter.install_values(model, donor_values)
            committed_values[i] = donor_values
            del vals
            student_cached = None
            teacher_cached = None
            cached_row_ids = None
            teacher_family = None
            dist.barrier()
            completed += 1
            if rank == 0:
                event('block_complete', block=block['name'], reused=False, parallel=True,
                      world_size=world_size, single_donor=b_roles[0])
            if limit is not None and completed >= limit:
                return False
            continue

        if student_cached is None or block['name'] in ('model.language_model.layers.0', 'model.layers.0') or cached_row_ids != block_row_ids:
            owners = assign_sample_owners(block_rows, b_roles, token_meta, world_size)
            my_rows = [r for r in block_rows if owners[r['id']] == rank]
            student_cached = capture_student_entrances_dist(root, state, model, block, my_rows)
            cached_row_ids = block_row_ids
            teacher_cached = None
            teacher_family = None

        if block['family'] == 'merger':
            student_cached = {k: {'h': v['h'], 'kw': {}} for k, v in student_cached.items()}

        use_mf = (state['method'] == 'modulefit' and mf.is_modulefit_block(block, scope_policy))
        if not use_mf:
            raise ValueError(f'Distributed ModuleFit received unexpected non-ModuleFit block: {block["name"]}')

        if block['family'] == 'merger' and teacher_cached is not None and teacher_family == 'vision':
            teacher_cached = {k: {'h': v['h'], 'kw': {}} for k, v in teacher_cached.items()}
            teacher_family = 'merger'
        elif teacher_cached is None or block['name'] in ('model.language_model.layers.0', 'model.layers.0') or teacher_family != block['family']:
            teacher_cached = capture_teacher_entrances_dist(
                root, state, model, device, block, my_rows, b_roles, b_readers
            )
            if block['family'] == 'merger':
                teacher_cached = {k: {'h': v['h'], 'kw': {}} for k, v in teacher_cached.items()}
            teacher_family = block['family']
            adapter.install_fallbacks(model, state['scope'], readers, include_operator=True, visual_readers=vis_readers)
            for idx_p in range(i):
                adapter.install_values(model, committed_values[idx_p])
            mf.configure_fast_prefix_attention(model, device, state['blocks'][:i], scope_policy)

        t_targets = step_teacher_block_dist(model, device, block, teacher_cached, my_rows, b_roles, b_readers)
        adapter.install_fallbacks(model, state['scope'], readers, include_operator=True, prefix=block['name'], visual_readers=vis_readers)

        values, mf_metrics = refine_block_dist(
            model, device, backend,
            block=block,
            student_cached=student_cached,
            teacher_targets=t_targets,
            token_meta=token_meta,
            my_rows=my_rows,
            all_rows=block_rows,
            roles=b_roles,
            mf_cfg=mf_cfg,
            regmean_alpha=state['config']['settings']['regmean_alpha'],
            readers=b_readers,
        )
        del t_targets

        if rank == 0:
            engine.store_block(root, state, block, values, {'modulefit': mf_metrics})
        committed_values[i] = values
        dist.barrier()

        student_cached = _replay_local_rows(model, device, block, student_cached, my_rows)
        completed += 1
        if rank == 0:
            event('block_complete', block=block['name'], reused=False, parallel=True, world_size=world_size)
        if limit is not None and completed >= limit:
            return False

    return True


def main(argv=None):
    p = argparse.ArgumentParser(description='Multi-process torchrun distributed ModuleFit worker')
    p.add_argument('pos_state_dir', nargs='?', default=None, help='Optional positional SMB state directory')
    p.add_argument('--state-dir', '--run', dest='state_dir', default=None, help='SMB state directory')
    p.add_argument('--devices', default=None, help='Comma-separated local device list (e.g. cuda:0,cuda:1 or cpu,cpu)')
    p.add_argument('--block-limit', '--limit', dest='limit', type=int, default=None)
    p.add_argument('--export-final', '--export', dest='export', action='store_true',
                   help='Have rank 0 export final checkpoint upon completion')
    p.add_argument('--parent-locked', action='store_true', help='Internal flag when caller already holds .run.lock')
    p.add_argument('--result-json', default=None, help='Optional path for rank 0 to write status JSON')
    args = p.parse_args(argv)

    target_dir = args.state_dir or args.pos_state_dir
    if not target_dir:
        raise ValueError('Specify SMB state directory via positional argument or --state-dir')
    root = clean(target_dir)
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    if args.devices:
        dev_list = [d.strip() for d in args.devices.split(',') if d.strip()]
        if local_rank >= len(dev_list):
            raise ValueError(f'LOCAL_RANK={local_rank} exceeds --devices ({dev_list})')
        device = dev_list[local_rank]
    else:
        device = f'cuda:{local_rank}'

    is_cuda = device.startswith('cuda:')
    backend = 'nccl' if is_cuda else 'gloo'
    if is_cuda:
        torch.cuda.set_device(int(device.split(':')[1]))

    init_kwargs = {'backend': backend, 'timeout': timedelta(hours=4)}
    if is_cuda:
        init_kwargs['device_id'] = torch.device(device)
    dist.init_process_group(**init_kwargs)

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    try:
        state = engine.load_run(root, inputs=True)
        if state['method'] != 'modulefit':
            raise ValueError(f'smb.modulefit_dist only supports modulefit, got {state["method"]}')
        if 'parameter_scope_policy' in state['config']:
            activate(state['config']['parameter_scope_policy'])

        lock_ctx = nullcontext() if (args.parent_locked or rank != 0) else lock(root / '.run.lock')
        with lock_ctx:
            cfg_threads = state['config']['settings']['cpu_threads']
            local_env = adapter.environment(device, state['config']['seed'], cfg_threads, True)
            engine.checked_doctor(root, state, local_env)
            local_world = int(os.environ.get('LOCAL_WORLD_SIZE', str(world_size)))
            torch.set_num_threads(max(1, cfg_threads // max(1, local_world)))
            all_envs = _all_gather_obj(local_env)
            all_devices = _all_gather_obj(device)
            if rank == 0:
                write(root / 'execution-runtime.json', all_envs[0])
                write(root / 'parallel-runtime.json', {
                    'devices': all_devices,
                    'mode': f'torchrun_multiprocess_{backend}_balanced',
                    'world_size': world_size,
                    'sample_reduction': False,
                    'runtime': all_envs,
                })

            dist.barrier()
            if (model_path(root) / '_SUCCESS.json').exists():
                res = engine.verify(root) if rank == 0 else {'status': 'VERIFIED_ON_RANK0'}
                if rank == 0 and args.result_json:
                    Path(args.result_json).write_text(json.dumps(res, ensure_ascii=False) + '\n', encoding='utf-8')
                dist.barrier()
                return res

            readers = load_inputs(state['config'])
            all_done = all(engine.checked_block(root, state, b) is not None for b in state['blocks'])
            complete = True
            if not all_done:
                model = adapter.load_model(state['config'], device)
                try:
                    complete = run_distributed_blocks(root, state, model, device, backend, readers, args.limit)
                finally:
                    del model
                    gc.collect()
                    if is_cuda:
                        torch.cuda.empty_cache()

            dist.barrier()
            res = {'status': 'BLOCKS_COMPLETE' if complete else 'PARTIAL_BLOCK_RUN_NOT_EXPORTED'}
            if rank == 0:
                if not complete:
                    res = {'status': 'PARTIAL_BLOCK_RUN_NOT_EXPORTED'}
                elif args.export:
                    res = engine.export(root, state, readers)
                if args.result_json:
                    Path(args.result_json).write_text(json.dumps(res, ensure_ascii=False) + '\n', encoding='utf-8')
            dist.barrier()
            return res
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
