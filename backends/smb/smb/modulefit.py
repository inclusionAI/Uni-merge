"""ModuleFit: per-block hierarchical CatBal RegMean++ Linear -> Component Fit (Attn -> FFN) -> Block Fit.

100% mathematically equivalent accelerated implementation:
  0. Equal-expert-mean initialization (`Mean`) for the block's parameters (2D weights + 1D norms/biases/convs),
     with NO redundant pre-stage `regmean_init`.
  1. Hierarchical Linear stage ('linear'): closed-form Token-Category-Balanced Native RegMean++
     (`alpha = settings['regmean_alpha']`, default `0.3`, `rhs_mode = 'student_gram'`) solved sequentially
     across the block's intra-block topological levels (4 levels on language & vision blocks, 2 on merger).
     Each prompt gives equal total weight across present token classes (`image : text : special`,
     with NO `1/||y_t||^2` norm division in the Gram matrix); unobserved input coordinates fall back to Base.
  2. Component stage ('attention' -> 'ffn', default 100 steps each, constant lr 2e-6) &
  3. Block stage ('block', default 100 steps, constant lr 1e-6):
     - Runtime-verified FlashAttention-2 / fused SDPA fast-path with `attention_mask=None` (`is_causal=True`
       on full-attention language layers, varlen / per-image SDPA on vision blocks; zero 4D mask allocations).
     - Sequence Group Packing (`pack_target_tokens = 32768`, `pack_max_seqs = 16`): precomputes frozen
       pre-attention `input_layernorm(x)` / `norm1(x)` ONCE before the 100-step `block` loop, packs
       `post_attention_layernorm + mlp` / `norm2 + mlp` across all sequences in each group into a single
       large Tensor-Core GEMM pass, evaluates vectorized FP32 relative-MSE loss, and runs ONE
       `torch.autograd.grad` per group with device-resident loss accumulation (zero per-sample GPU->CPU sync).
     - Large Tensor-Core FFN chunks (`token_chunk = 65536`), single coalesced flat FP32 gradient buffer,
       and fused multi-tensor FP32 master `Adam(foreach=True)` + `torch._foreach_copy_`.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
import copy
import inspect
import json
import math
from pathlib import Path
import re
import time
import torch

from . import adapter
from .common import event, finite
from .training_attention import configure_training_attention, RECOMPUTE_ATTN_IMPL

CATBAL_SOLVER = 'catbal_native_regmean_plusplus'
CATBAL_OBJECTIVE = 'sample_mean_of_class_means_of_per_token_mse_with_regmeanpp_diagonal_shrinkage'
OBJECTIVE = 'sample_mean_of_class_means_of_per_token_mse_over_expert_mean_square'
VALID_STAGES = ('linear', 'attention', 'ffn', 'block')
STAT_TOKEN_CHUNK = 16384
DEAD_ACTIVATION_EPS = 1e-6
DEFAULT_PACK_TARGET_TOKENS = 32768
DEFAULT_PACK_MAX_SEQS = 16
_DECODER_EXPLICIT_KWARGS = frozenset(('position_embeddings', 'attention_mask', 'position_ids', 'past_key_values'))
DEFAULT_MODULEFIT_BLOCKS = (
    'model.visual.blocks.*',
    'model.visual.merger',
    'model.language_model.layers.*',
)
DEFAULT_SETTINGS = {
    'steps': 100,
    'lr': 2e-6,
    'block_lr': 1e-6,
    'lr_decay_every': 100,
    'lr_multiplier': 0.5,
    'stages': ['linear', 'attention', 'ffn', 'block'],
    'token_chunk': 65536,
    'pack_target_tokens': DEFAULT_PACK_TARGET_TOKENS,
    'pack_max_seqs': DEFAULT_PACK_MAX_SEQS,
}


class _MergerFFN(torch.nn.Module):
    """View over `Qwen3_5VisionPatchMerger`'s 2-layer MLP (`linear_fc1 -> act_fn -> linear_fc2`) after `norm`."""
    def __init__(self, merger: torch.nn.Module):
        super().__init__()
        self.linear_fc1 = merger.linear_fc1
        self.act_fn = merger.act_fn
        self.linear_fc2 = merger.linear_fc2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


@contextmanager
def fast_runtime_context(devices):
    """Allow fused FlashAttention-2 / cuDNN SDPA backward kernels under deterministic mode on CUDA."""
    has_cuda = any(str(d).startswith('cuda') for d in devices)
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    changed = False
    if has_cuda and prev_det and not prev_warn:
        torch.use_deterministic_algorithms(True, warn_only=True)
        changed = True
    try:
        yield
    finally:
        if changed:
            torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)


def validate_settings(mf):
    if not isinstance(mf, dict):
        raise ValueError('settings.modulefit must be a dict')
    allowed = {
        'steps', 'lr', 'block_lr',
        'lr_decay_every', 'lr_multiplier', 'stages', 'token_chunk',
        'pack_target_tokens', 'pack_max_seqs',
    }
    if set(mf) - allowed:
        raise ValueError('unknown modulefit settings: ' + ', '.join(sorted(set(mf) - allowed)))
    steps = mf.get('steps', DEFAULT_SETTINGS['steps'])
    if type(steps) is not int or steps < 1:
        raise ValueError('modulefit.steps must be a positive integer')
    decay = mf.get('lr_decay_every', DEFAULT_SETTINGS['lr_decay_every'])
    if type(decay) is not int or decay < 0:
        raise ValueError('modulefit.lr_decay_every must be a non-negative integer')
    for int_key in ('token_chunk', 'pack_target_tokens', 'pack_max_seqs'):
        val = mf.get(int_key, DEFAULT_SETTINGS[int_key])
        if type(val) is not int or val < 1:
            raise ValueError(f'modulefit.{int_key} must be a positive integer')
    for key in ('lr', 'block_lr'):
        val = mf.get(key, DEFAULT_SETTINGS[key])
        if type(val) not in (int, float) or not math.isfinite(val) or val <= 0:
            raise ValueError(f'modulefit.{key} must be a positive finite number')
    mult = mf.get('lr_multiplier', DEFAULT_SETTINGS['lr_multiplier'])
    if type(mult) not in (int, float) or not math.isfinite(mult) or not (0 < mult <= 1):
        raise ValueError('modulefit.lr_multiplier must be in (0, 1]')
    stages = mf.get('stages', DEFAULT_SETTINGS['stages'])
    if (
        not isinstance(stages, (list, tuple))
        or not stages
        or any(s not in VALID_STAGES for s in stages)
        or list(stages) != [s for s in VALID_STAGES if s in stages]
    ):
        raise ValueError("modulefit.stages must be a non-empty ordered subset of ('linear', 'attention', 'ffn', 'block')")


def resolve_settings(settings, scope_policy=None):
    merged = dict(DEFAULT_SETTINGS)
    if scope_policy and 'modulefit_stages' in scope_policy:
        merged['stages'] = list(scope_policy['modulefit_stages'])
    if 'modulefit' in settings and settings['modulefit'] is not None:
        merged.update(dict(settings['modulefit']))
    merged['stages'] = list(merged['stages'])
    validate_settings(merged)
    return merged


def is_modulefit_block(block, scope_policy=None):
    if block.get('table') or block.get('family') not in {'vision', 'merger', 'language'}:
        return False
    patterns = (scope_policy or {}).get('modulefit_blocks') or list(DEFAULT_MODULEFIT_BLOCKS)
    name = block['name']
    return any(re.match(p, name) or re.match(p, name + '.weight') for p in patterns)


def attention_branch_name(block_mod):
    if hasattr(block_mod, 'linear_attn'):
        return 'linear_attn'
    if hasattr(block_mod, 'self_attn'):
        return 'self_attn'
    if hasattr(block_mod, 'attn'):
        return 'attn'
    return None


def attention_submodule(block_mod):
    branch = attention_branch_name(block_mod)
    return getattr(block_mod, branch) if branch is not None else None


def linear_level_layout(block_mod):
    """Return topological levels of `nn.Linear` relative paths inside `block_mod` (language, vision, or merger)."""
    if hasattr(block_mod, 'linear_attn') or hasattr(block_mod, 'self_attn'):
        full = not hasattr(block_mod, 'linear_attn')
        branch = 'self_attn' if full else 'linear_attn'
        l1_names = ('q_proj', 'k_proj', 'v_proj') if full else ('in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b')
        l2_name = 'o_proj' if full else 'out_proj'
        return (
            (1, tuple(f'{branch}.{nm}' for nm in l1_names)),
            (2, (f'{branch}.{l2_name}',)),
            (3, ('mlp.gate_proj', 'mlp.up_proj')),
            (4, ('mlp.down_proj',)),
        )
    if hasattr(block_mod, 'attn') and hasattr(block_mod, 'mlp'):
        return (
            (1, ('attn.qkv',)),
            (2, ('attn.proj',)),
            (3, ('mlp.linear_fc1',)),
            (4, ('mlp.linear_fc2',)),
        )
    if hasattr(block_mod, 'linear_fc1') and hasattr(block_mod, 'linear_fc2'):
        return (
            (1, ('linear_fc1',)),
            (2, ('linear_fc2',)),
        )
    raise ValueError(f'Unsupported ModuleFit block architecture: {type(block_mod).__name__}')


def output_tensor(out):
    return out[0] if isinstance(out, tuple) else out


def _seq_len(x: torch.Tensor) -> int:
    if x.ndim == 3:
        return int(x.shape[1])
    if x.ndim == 2:
        return int(x.shape[0])
    raise ValueError(f'Expected 2D or 3D activation tensor, got shape {tuple(x.shape)}')


def update_lr(initial_lr, completed_steps, decay_every, multiplier=0.5):
    if decay_every == 0:
        return float(initial_lr)
    return float(initial_lr) * (float(multiplier) ** (completed_steps // decay_every))


def _set_block_attn_impl(block_mod, impl_name: str):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5VisionAttention
    changed = 0
    for submodule in block_mod.modules():
        if isinstance(submodule, (Qwen3_5Attention, Qwen3_5VisionAttention)):
            cfg_copy = copy.copy(submodule.config)
            cfg_copy._attn_implementation = impl_name
            submodule.config = cfg_copy
            changed += 1
    return changed


def preferred_fast_attn_candidates(device) -> tuple[str, ...]:
    is_cuda = str(device).startswith('cuda')
    if is_cuda:
        try:
            from transformers.utils import is_flash_attn_2_available
            if is_flash_attn_2_available():
                return ('flash_attention_2', 'sdpa')
        except Exception:
            pass
    return ('sdpa',)


def _is_qwen4_moe(model) -> bool:
    return getattr(getattr(model, 'config', None), 'model_type', 'qwen3_5') in adapter.QWEN4_MOE_MODEL_TYPES


def _is_qwen_moe(model) -> bool:
    return getattr(getattr(model, 'config', None), 'model_type', 'qwen3_5') in adapter.QWEN_MOE_MODEL_TYPES


def _is_gemma4(model) -> bool:
    return getattr(getattr(model, 'config', None), 'model_type', 'qwen3_5') in adapter.GEMMA4_MODEL_TYPES


def configure_fast_prefix_attention(model, device, blocks, scope_policy=None):
    """Ensure restored prefix ModuleFit blocks use the same fast attention kernel on resume."""
    if _is_qwen_moe(model) or _is_gemma4(model):
        return
    cand = preferred_fast_attn_candidates(device)[0]
    for b in blocks:
        if is_modulefit_block(b, scope_policy):
            bm = model.get_submodule(b['name'])
            if attention_branch_name(bm) in {'self_attn', 'attn'}:
                _set_block_attn_impl(bm, cand)
                setattr(bm, '_modulefit_fast_attn_state', (cand, True))


@torch.no_grad()
def configure_fast_block_attention(models, devices, block, sample_cached=None) -> tuple[str, bool]:
    """Configure runtime-verified FlashAttention-2 / fused SDPA and `attention_mask=None` on `block`.

    Returns `(attn_impl, fast_causal_none)`. On full-attention language blocks and vision blocks, verifies
    on `sample_cached` that the fused kernel (and `attention_mask=None` for unpadded causal language tokens)
    matches the reference `eager` output within `rel_diff < 5e-3`, falling back automatically if needed.
    """
    block_name = block['name']
    block_mod0 = models[0].get_submodule(block_name)
    cache_attr = '_modulefit_fast_attn_state'
    if _is_qwen_moe(models[0]) or _is_gemma4(models[0]):
        state = ('eager', False)
        for m in models:
            setattr(m.get_submodule(block_name), cache_attr, state)
        return state
    cached_state = getattr(block_mod0, cache_attr, None)
    if cached_state is not None:
        impl_name, fast_causal_none = cached_state
        for m in models[1:]:
            b_m = m.get_submodule(block_name)
            if getattr(b_m, cache_attr, None) != cached_state:
                _set_block_attn_impl(b_m, impl_name)
                setattr(b_m, cache_attr, cached_state)
        return impl_name, fast_causal_none

    branch = attention_branch_name(block_mod0)
    if branch not in {'self_attn', 'attn'}:
        state = ('none', True)
        for m in models:
            setattr(m.get_submodule(block_name), cache_attr, state)
        return state

    device0 = devices[0]
    candidates = preferred_fast_attn_candidates(device0)

    if sample_cached is None:
        chosen = candidates[0]
        for m in models:
            bm = m.get_submodule(block_name)
            _set_block_attn_impl(bm, chosen)
            setattr(bm, cache_attr, (chosen, True))
        return chosen, True

    ctx = torch.cuda.device(device0) if str(device0).startswith('cuda') else nullcontext()
    with ctx, fast_runtime_context([device0]):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ref_impl = (
            'smb_calibration_eager'
            if (block['family'] == 'language' and 'smb_calibration_eager' in ALL_ATTENTION_FUNCTIONS)
            else 'eager'
        )
        # Reference forward using eager (+ explicit 4D causal mask on language full_attention)
        _set_block_attn_impl(block_mod0, ref_impl)
        h_ref, kw_ref = prepare_block_kwargs(models[0], block, sample_cached, device0, fast_causal_none=False)
        out_ref = output_tensor(block_mod0(h_ref, **kw_ref)).float()
        ref_norm = out_ref.norm().clamp_min(1e-30)

        chosen_impl = None
        chosen_fast_none = False
        for cand in candidates:
            try:
                _set_block_attn_impl(block_mod0, cand)
                h_fast, kw_fast = prepare_block_kwargs(models[0], block, sample_cached, device0, fast_causal_none=True)
                out_fast = output_tensor(block_mod0(h_fast, **kw_fast)).float()
                if bool(torch.isfinite(out_fast).all()):
                    rel_diff = float(((out_fast - out_ref).norm() / ref_norm).cpu().item())
                    if rel_diff < 5e-3:
                        chosen_impl = cand
                        chosen_fast_none = True
                        break
            except Exception:
                continue

        if chosen_impl is None:
            configure_training_attention(block_mod0)
            chosen_impl = RECOMPUTE_ATTN_IMPL
            chosen_fast_none = False

    state = (chosen_impl, chosen_fast_none)
    for m in models:
        bm = m.get_submodule(block_name)
        if chosen_impl == RECOMPUTE_ATTN_IMPL:
            configure_training_attention(bm)
        else:
            _set_block_attn_impl(bm, chosen_impl)
        setattr(bm, cache_attr, state)
    return state


def special_token_ids(base_path, model_config):
    base_dir = Path(base_path)
    special = set()
    if (base_dir / 'tokenizer_config.json').is_file() or (base_dir / 'tokenizer.json').is_file():
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(
                str(base_dir),
                local_files_only=True,
                trust_remote_code=(getattr(model_config, 'model_type', None) in ('qwen4_moe', 'qwen4_exp')),
            )
            special.update(int(x) for x in tok.all_special_ids)
            for k, v in getattr(tok, 'added_tokens_decoder', {}).items():
                if getattr(v, 'special', False):
                    special.add(int(k))
        except Exception:
            if (base_dir / 'tokenizer.json').is_file():
                doc = json.loads((base_dir / 'tokenizer.json').read_text(encoding='utf-8'))
                for item in doc.get('added_tokens', ()):
                    if item.get('special') and isinstance(item.get('id'), int):
                        special.add(item['id'])
    if not special:
        text_cfg = getattr(model_config, 'text_config', model_config)
        for obj in (model_config, text_cfg):
            for attr in ('vision_start_token_id', 'vision_end_token_id', 'video_token_id',
                         'bos_token_id', 'eos_token_id', 'pad_token_id'):
                val = getattr(obj, attr, None)
                if isinstance(val, int):
                    special.add(val)
                elif isinstance(val, (list, tuple)):
                    special.update(int(x) for x in val if isinstance(x, int))
    image_id = getattr(model_config, 'image_token_id', None)
    if isinstance(image_id, int):
        special.discard(image_id)
    return torch.tensor(sorted(special), dtype=torch.long)


def group_weights(ids, image_id, special_ids):
    """Equal total weight across each present token class (image, text, special) within one prompt."""
    if ids.ndim != 1:
        raise ValueError('Expected 1D token ID tensor per prompt')
    image = ids.eq(image_id) if isinstance(image_id, int) else torch.zeros_like(ids, dtype=torch.bool)
    spec_ids = special_ids.to(ids.device)
    special = (torch.isin(ids, spec_ids) & ~image) if spec_ids.numel() > 0 else torch.zeros_like(ids, dtype=torch.bool)
    masks = torch.stack((image, ~(image | special), special))
    counts = masks.sum(1)
    present = counts.gt(0)
    if not bool(present.any()):
        raise ValueError('Prompt has zero tokens across all classes')
    weights = (masks.float() / counts.clamp_min(1)[:, None]).sum(0) / present.sum().float()
    return weights.detach().cpu(), counts.detach().to(dtype=torch.int64, device='cpu')


def build_token_metadata(rows, read_input, base_path, model_config):
    spec_ids = special_token_ids(base_path, model_config)
    image_id = getattr(model_config, 'image_token_id', None)
    meta = {}
    for row in rows:
        inp = read_input(row)
        ids = inp['input_ids'][0]
        w, c = group_weights(ids, image_id, spec_ids)
        meta[row['id']] = {'weights': w, 'counts': c, 'length': int(ids.numel())}
    return meta


def sample_token_weights(block_family: str, rid: str, num_tokens: int, token_meta: dict) -> torch.Tensor:
    """Return per-token category-balanced weights summing to 1.0 for one sample in `block_family`."""
    if num_tokens <= 0:
        raise ValueError(f'Non-positive token count ({num_tokens}) for sample {rid}')
    if block_family == 'language':
        w = token_meta[rid]['weights']
        if int(w.numel()) != num_tokens:
            raise ValueError(f'Language token metadata length mismatch for {rid}: {w.numel()} vs {num_tokens}')
        return w
    # Vision & merger blocks process exclusively image tokens (1 present class -> uniform 1/T per sample)
    return torch.full((num_tokens,), 1.0 / float(num_tokens), dtype=torch.float32)


def relative_weights(target, weights, *, block_name, role, sample_id):
    """Divide token class weight by per-token expert target mean-square energy."""
    t = target.detach().float()
    t_2d = t.reshape(-1, t.shape[-1])
    energy = t_2d.square().mean(dim=-1)
    w = weights.detach().to(device=energy.device, dtype=torch.float32)
    if energy.shape != w.shape:
        raise ValueError(f'Token weight/target length mismatch in {block_name} ({role}/{sample_id}): {w.shape} vs {energy.shape}')
    invalid = (energy <= 0) | ~energy.isfinite()
    if bool(invalid.any()):
        pos = invalid.nonzero().flatten().cpu().tolist()[:16]
        raise ValueError(f'Non-positive or non-finite expert target energy in {block_name} ({role}/{sample_id}) at {pos}')
    rel = (w / energy).cpu()
    return rel, float(energy.min().cpu().item()), float(energy.max().cpu().item())


def prepare_block_kwargs(model, block, cached, device, *, fast_causal_none=None):
    module = model.get_submodule(block['name'])
    h = cached['h'].to(device)
    if block['family'] == 'merger':
        return h, {}
    kw = adapter.tree_to(cached['kw'], device)
    if block['family'] == 'language':
        if _is_qwen4_moe(model):
            kw['cache'] = None
            kw.pop('past_key_values', None)
            kw.pop('use_cache', None)
            return h, kw
        if _is_gemma4(model):
            return h, adapter.gemma4_layer_kwargs(model, module, h, kw, device)
        kw['past_key_values'] = None
        kw['use_cache'] = False
        if fast_causal_none is None:
            cached_state = getattr(module, '_modulefit_fast_attn_state', None)
            fast_causal_none = bool(cached_state[1]) if cached_state is not None else False
        if getattr(module, 'layer_type', getattr(module, 'block_type', None)) in ('full_attention', None) and not fast_causal_none:
            from transformers.masking_utils import create_causal_mask
            text_cfg = getattr(model.config, 'text_config', model.config)
            kw['attention_mask'] = create_causal_mask(
                config=text_cfg,
                inputs_embeds=h,
                attention_mask=torch.ones(h.shape[:2], device=device, dtype=torch.long),
                past_key_values=None,
                position_ids=kw.get('position_ids'),
            )
        else:
            kw['attention_mask'] = None
    return h, kw


def token_balanced_row_shards(rows, cached_or_meta, num_lanes):
    """Partition `rows` across `num_lanes` balancing token counts deterministically."""
    if num_lanes <= 1:
        return [list(rows)]
    buckets = [[] for _ in range(num_lanes)]
    loads = [0] * num_lanes

    def _row_len(row):
        rid = row['id']
        if cached_or_meta and rid in cached_or_meta:
            entry = cached_or_meta[rid]
            if isinstance(entry, dict) and 'h' in entry:
                return _seq_len(entry['h'])
            if isinstance(entry, dict) and 'length' in entry:
                return int(entry['length'])
        return 1

    indexed = sorted(enumerate(rows), key=lambda pair: (-_row_len(pair[1]), pair[0]))
    for _, row in indexed:
        lane = min(range(num_lanes), key=lambda l: (loads[l], l))
        buckets[lane].append(row)
        loads[lane] += _row_len(row)
    return buckets


def _run_lanes(models, devices, executors, lane_fn, items):
    if executors is None or len(models) == 1:
        device = devices[0]
        ctx = torch.cuda.device(device) if str(device).startswith('cuda') else nullcontext()
        with ctx:
            return [lane_fn(models[0], device, item) for item in items]
    futures = []
    for idx, item in enumerate(items):
        lane = idx % len(models)
        device = devices[lane]

        def _task(m=models[lane], d=device, it=item):
            ctx = torch.cuda.device(d) if str(d).startswith('cuda') else nullcontext()
            with ctx:
                return lane_fn(m, d, it)

        futures.append(executors[lane].submit(_task))
    try:
        return [f.result() for f in futures]
    except BaseException:
        for f in futures:
            f.cancel()
        for f in futures:
            if not f.cancelled():
                try:
                    f.result()
                except BaseException:
                    pass
        raise


@torch.no_grad()
def capture_teacher_entrances(models, devices, executors, block, rows, roles, readers, read_input):
    """Capture each expert's native boundary activations entering `block['name']`."""
    by_role = {role: [r for r in rows if r['role'] == role] for role in roles}
    role_readers = [(role, reader) for role, reader in zip(roles, readers[1:]) if by_role[role]]

    def _capture_one(model, device, pair):
        role, reader = pair
        adapter.install_source(model, reader)
        out = {}
        for row in by_role[role]:
            out[row['id']] = adapter.capture(model, block['name'], read_input(row))
        event('modulefit_teacher_entrance_captured', block=block['name'], role=role, samples=len(out), device=str(device))
        return out

    parts = _run_lanes(models, devices, executors, _capture_one, role_readers)
    merged = {}
    for part in parts:
        merged.update(part)
    return merged


@torch.no_grad()
def step_teacher_block(models, devices, executors, block, teacher_cached, rows, roles, readers, advance_cache=True, need_subtargets=True):
    """Run each native expert block ONCE per sample, capturing attention, MLP, and post-block targets."""
    if rows:
        first_rid = rows[0]['id']
        if first_rid in teacher_cached:
            configure_fast_block_attention(models, devices, block, teacher_cached[first_rid])
    by_role = {role: [r for r in rows if r['role'] == role] for role in roles}
    role_readers = [(role, reader) for role, reader in zip(roles, readers[1:]) if by_role[role]]

    with fast_runtime_context(devices):
        def _step_one(model, device, pair):
            role, reader = pair
            with adapter.active_block(model, block['name']):
                adapter.install_source(model, reader, block['name'])
                block_mod = model.get_submodule(block['name'])
                attn_mod = attention_submodule(block_mod) if need_subtargets else None
                mlp_mod = getattr(block_mod, 'mlp', None) if need_subtargets else None
                slot = {}
                handles = []
                if attn_mod is not None:
                    handles.append(attn_mod.register_forward_hook(lambda _m, _a, out: slot.__setitem__('a', output_tensor(out).detach())))
                if mlp_mod is not None:
                    handles.append(mlp_mod.register_forward_hook(lambda _m, _a, out: slot.__setitem__('m', output_tensor(out).detach())))
                ht_in, a_out, m_out, b_out, next_t = {}, {}, {}, {}, {}
                try:
                    for row in by_role[role]:
                        rid = row['id']
                        slot.clear()
                        ht_in[rid] = teacher_cached[rid]['h']
                        h, kw = prepare_block_kwargs(model, block, teacher_cached[rid], device)
                        res = output_tensor(block_mod(h, **kw)).detach()
                        finite(res, f"{block['name']} teacher block {rid}")
                        b_cpu = res.cpu()
                        if attn_mod is not None:
                            finite(slot['a'], f"{block['name']} teacher attn {rid}")
                            a_out[rid] = slot['a'].cpu()
                        if mlp_mod is not None:
                            finite(slot['m'], f"{block['name']} teacher mlp {rid}")
                            m_out[rid] = slot['m'].cpu()
                        elif need_subtargets:
                            m_out[rid] = b_cpu
                        b_out[rid] = b_cpu
                        next_kw = {} if block['family'] == 'merger' else teacher_cached[rid]['kw']
                        next_t[rid] = {'h': b_cpu, 'kw': next_kw}
                finally:
                    for h_hook in handles:
                        h_hook.remove()
            return ht_in, a_out, m_out, b_out, next_t

        parts = _run_lanes(models, devices, executors, _step_one, role_readers)
    ht_in_all, attn_targets, mlp_targets, block_targets = {}, {}, {}, {}
    for ht_p, a_p, m_p, b_p, next_p in parts:
        ht_in_all.update(ht_p)
        attn_targets.update(a_p)
        mlp_targets.update(m_p)
        block_targets.update(b_p)
        if advance_cache:
            teacher_cached.update(next_p)
    return {
        'ht_in': ht_in_all,
        'attn': attn_targets,
        'mlp': mlp_targets,
        'block': block_targets,
    }


class _StopSubmodule(Exception):
    pass


@torch.no_grad()
def accumulate_catbal_gram(
    G_mat: torch.Tensor,
    x_tensor: torch.Tensor,
    w_1d: torch.Tensor,
    chunk_size: int = STAT_TOKEN_CHUNK,
    min_activation: float = DEAD_ACTIVATION_EPS,
):
    """Accumulate prompt-normalized category-balanced FP64 input Gram `X^T diag(w) X` (NO `1/||y||^2` division).

    Zeroes out activations with `|x| < min_activation` (default `1e-6`) for both ViT and LLM linear layers
    so dead/near-zero channels produce exact zero Gram rows/columns and fall back to `base_weight`.
    """
    if min_activation < 0 or not math.isfinite(min_activation):
        raise ValueError(f'min_activation must be a non-negative finite float, got {min_activation}')
    x_2d = x_tensor.detach().reshape(-1, x_tensor.shape[-1])
    w_f64 = w_1d.detach().to(device=x_2d.device, dtype=torch.float64)
    if x_2d.shape[0] != w_f64.shape[0]:
        raise ValueError(f'Gram input/weight token mismatch: {x_2d.shape[0]} vs {w_f64.shape[0]}')
    w_sum = float(w_f64.sum().cpu().item())
    if bool((w_f64 < 0).any()) or not math.isclose(w_sum, 1.0, rel_tol=1e-4, abs_tol=1e-4):
        raise ValueError('Category-balanced prompt token weights must be non-negative and sum to 1.0')
    for xc, wc in zip(x_2d.split(chunk_size), w_f64.split(chunk_size)):
        sw = wc.sqrt().unsqueeze(1)
        xc_f64 = xc.to(torch.float64)
        if min_activation > 0:
            xc_f64 = torch.where(xc_f64.abs() < min_activation, torch.zeros_like(xc_f64), xc_f64)
        xf = xc_f64 * sw
        G_mat.addmm_(xf.T, xf)


@torch.no_grad()
def solve_linear_catbal_regmeanpp(
    init_weight: torch.Tensor,
    base_weight: torch.Tensor,
    expert_weights: list[torch.Tensor],
    G_total: list[torch.Tensor],
    *,
    sample_counts: list[int],
    roles: list[str],
    alpha: float,
    device,
    label: str,
):
    """Solve on the requested device, using CPU FP64 for wide or memory-limited CUDA solves.

    Return the same CPU BF16 weight as the original solver; callers install it
    on the destination parameter's device and dtype.
    """
    target = torch.device(device)
    d_in = init_weight.shape[1]
    kwargs = dict(sample_counts=sample_counts, roles=roles, alpha=alpha, label=label)
    tensors = (init_weight, base_weight, expert_weights, G_total)
    if target.type != 'cuda':
        return _solve_linear_catbal_regmeanpp(*tensors, device=target, **kwargs)
    if d_in < 10000:
        try:
            return _solve_linear_catbal_regmeanpp(*tensors, device=target, **kwargs)
        except RuntimeError as exc:
            if (not isinstance(exc, torch.cuda.OutOfMemoryError)
                    and 'out of memory' not in str(exc).lower()
                    and 'CUBLAS_STATUS_ALLOC_FAILED' not in str(exc)):
                raise
            # Leave the exception scope before reclaiming GPU allocations.
    event('modulefit_linear_cpu_fp64_fallback', key=label, input_width=d_in,
          experts=len(roles), requested_device=str(target))
    with torch.cuda.device(target):
        torch.cuda.empty_cache()
    return _solve_linear_catbal_regmeanpp(*tensors, device=torch.device('cpu'), **kwargs)


def _solve_linear_catbal_regmeanpp(
    init_weight: torch.Tensor,
    base_weight: torch.Tensor,
    expert_weights: list[torch.Tensor],
    G_total: list[torch.Tensor],
    *,
    sample_counts: list[int],
    roles: list[str],
    alpha: float,
    device,
    label: str,
):
    """Exact FP64 closed-form Token-Category-Balanced Native RegMean++ solver (`rhs_mode = 'student_gram'`).

    Solves `(sum_e G_tilde_e) (W*)^T = sum_e G_tilde_e W_e^T` where
    `G_e = (1 / S_e) sum_s X_{e,s}^T diag(w_{e,s}) X_{e,s}` and
    `G_tilde_e = alpha * G_e + (1 - alpha) * diag(G_e)`, falling back to `base_weight` on unobserved input dims.
    """
    if not (0.0 <= float(alpha) <= 1.0) or not math.isfinite(float(alpha)):
        raise ValueError(f'Invalid regmean_alpha for {label}: {alpha}')
    alpha = float(alpha)
    num_experts = len(roles)
    if len(expert_weights) != num_experts or len(G_total) != num_experts or len(sample_counts) != num_experts:
        raise ValueError(f'Mismatched expert/Gram inventory in {label}')
    active_experts = [e for e, cnt in enumerate(sample_counts) if cnt > 0]
    if not active_experts:
        raise ValueError(f'At least one expert requires >= 1 calibration sample in {label}')

    d_out, d_in = init_weight.shape
    G_hat = [None] * num_experts
    G_shrunk = [None] * num_experts
    for e in active_experts:
        g_e = (G_total[e].to(device=device) / float(sample_counts[e])).to(dtype=torch.float64)
        g_e = 0.5 * (g_e + g_e.T)
        if bool((g_e.diagonal() < 0).any()):
            raise ValueError(f'Negative Gram diagonal in {label} for expert {roles[e]}')
        g_tilde = alpha * g_e
        g_tilde.diagonal().add_((1.0 - alpha) * g_e.diagonal())
        G_hat[e] = g_e
        G_shrunk[e] = g_tilde

    We_fp64 = [w.detach().to(torch.bfloat16).to(device=device, dtype=torch.float64) for w in expert_weights]
    LHS = sum(G_shrunk[e] for e in active_experts)
    LHS = 0.5 * (LHS + LHS.T)
    RHS = sum(We_fp64[e] @ G_shrunk[e] for e in active_experts)

    active = LHS.diagonal() > 0
    dead = ~active
    dead_count = int(dead.sum().item())
    if dead_count > 0:
        if bool((LHS[dead] != 0).any()) or bool((LHS[:, dead] != 0).any()):
            raise RuntimeError(f'Non-zero off-diagonal on zero-diagonal Gram coordinate in {label}')
        W_star = base_weight.detach().to(torch.bfloat16).to(device=device, dtype=torch.float64).clone()
    else:
        W_star = torch.empty((d_out, d_in), dtype=torch.float64, device=device)

    if bool(active.any()):
        LHS_act = 0.5 * (LHS[active][:, active] + LHS[active][:, active].T)
        RHS_act = RHS[:, active]
        try:
            L_chol = torch.linalg.cholesky(LHS_act)
            solved_T = torch.cholesky_solve(RHS_act.T.contiguous(), L_chol)
            W_star[:, active] = solved_T.T
        except torch.linalg.LinAlgError:
            solved_T = torch.linalg.lstsq(LHS_act.cpu(), RHS_act.T.contiguous().cpu()).solution
            W_star[:, active] = solved_T.T.to(device=device, dtype=torch.float64)
        kkt_num = float((W_star[:, active] @ LHS_act - RHS_act).norm().cpu().item())
        kkt_den = max(float(RHS_act.norm().cpu().item()), 1e-30)
        kkt_rel = kkt_num / kkt_den
    else:
        kkt_rel = 0.0

    if not math.isfinite(kkt_rel) or kkt_rel > 1e-5:
        raise FloatingPointError(f'Closed-form RegMean++ KKT residual too large in {label}: {kkt_rel}')

    def _eval_discrepancy(W_bf16: torch.Tensor):
        W_d = W_bf16.to(device=device, dtype=torch.float64)
        vals = []
        for e in range(num_experts):
            if G_hat[e] is None:
                vals.append(0.0)
                continue
            diff = W_d - We_fp64[e]
            ell_e = float(((diff * (diff @ G_hat[e])).sum() / d_out).cpu().item())
            ell_e = 0.0 if (-1e-12 < ell_e < 0.0) else ell_e
            if not math.isfinite(ell_e):
                raise FloatingPointError(f'Non-finite ModuleFit linear loss in {label}: {ell_e}')
            vals.append(ell_e)
        mean_val = sum(vals[e] for e in active_experts) / len(active_experts)
        return vals, mean_val

    init_bf16 = init_weight.detach().to(torch.bfloat16)
    final_bf16 = W_star.to(torch.bfloat16)
    vals0, mean0 = _eval_discrepancy(init_bf16)
    vals1, mean1 = _eval_discrepancy(final_bf16)

    curve = [
        {'step': 0, 'lr': None, 'mean_loss': mean0, 'experts': dict(zip(roles, vals0))},
        {'step': 1, 'lr': None, 'mean_loss': mean1, 'experts': dict(zip(roles, vals1))},
    ]
    meta = {
        'solver': CATBAL_SOLVER,
        'regmean_alpha': alpha,
        'rhs_mode': 'student_gram',
        'g_bar': float(LHS.diagonal().mean().cpu().item()),
        'dead_dims': dead_count,
        'kkt_rel_residual': kkt_rel,
    }
    return final_bf16.cpu().contiguous(), curve, meta


def fit_linear_hierarchical(
    models,
    devices,
    executors,
    *,
    block,
    selected_keys,
    student_cached,
    token_meta,
    rows,
    roles,
    readers,
    regmean_alpha,
):
    """Multi-level intra-block closed-form Category-Balanced Native RegMean++ Linear alignment."""
    started = time.perf_counter()
    block_name = block['name']
    block_family = block['family']
    if rows and rows[0]['id'] in student_cached:
        configure_fast_block_attention(models, devices, block, student_cached[rows[0]['id']])
    block_mod0 = models[0].get_submodule(block_name)
    levels = linear_level_layout(block_mod0)
    layout = dict(levels)
    num_experts = len(roles)
    num_lanes = len(models)
    role_to_idx = {r: i for i, r in enumerate(roles)}
    sample_counts = [sum(1 for r in rows if r['role'] == role) for role in roles]
    active_experts = [e for e, c in enumerate(sample_counts) if c > 0]
    shards = token_balanced_row_shards(rows, student_cached, num_lanes)

    sublayer_reports = {}
    sublayer_curves = {}

    def _selected_sublayers(level_idx):
        if level_idx not in layout:
            return []
        chosen = []
        for sr in layout[level_idx]:
            if f'{block_name}.{sr}.weight' in selected_keys:
                mod = block_mod0.get_submodule(sr)
                if not isinstance(mod, torch.nn.Linear):
                    raise ValueError(f'Hierarchical linear stage requires nn.Linear at {block_name}.{sr}')
                chosen.append(sr)
        return chosen

    def _solve_and_install_level(level_idx, sub_rels, lane_grams_list):
        if not sub_rels:
            return
        reduced = {}
        for sr in sub_rels:
            mod = block_mod0.get_submodule(sr)
            _, d_in = mod.weight.shape
            G_tot = [torch.zeros((d_in, d_in), dtype=torch.float64) for _ in range(num_experts)]
            for part_grams in lane_grams_list:
                if sr not in part_grams:
                    continue
                for e in range(num_experts):
                    G_tot[e].add_(part_grams[sr][e].cpu())
            full_key = f'{block_name}.{sr}.weight'
            base_w = readers[0].get(full_key)
            exp_ws = [r.get(full_key) for r in readers[1:]]
            reduced[sr] = (mod.weight.detach().cpu(), base_w, exp_ws, G_tot)

        def _solve_one(_model, device, sr):
            init_w, base_w, exp_ws, G_tot = reduced[sr]
            w_bf16, curve, meta = solve_linear_catbal_regmeanpp(
                init_w, base_w, exp_ws, G_tot,
                sample_counts=sample_counts,
                roles=roles,
                alpha=regmean_alpha,
                device=device,
                label=f'{block_name}.{sr}',
            )
            return sr, w_bf16, curve, meta

        solved = _run_lanes(models, devices, executors, _solve_one, sub_rels)
        with torch.no_grad():
            for sr, w_bf16, curve, meta in solved:
                for m in models:
                    p = m.get_submodule(f'{block_name}.{sr}').weight
                    p.copy_(w_bf16.to(device=p.device, dtype=p.dtype))
                sublayer_reports[sr] = {
                    'level': level_idx,
                    'initial_mean_loss': curve[0]['mean_loss'],
                    'final_mean_loss': curve[-1]['mean_loss'],
                    'curve': curve,
                    **meta,
                }
                sublayer_curves[sr] = curve
                event(
                    'modulefit_linear_sublayer',
                    block=block_name,
                    level=level_idx,
                    sublayer=sr,
                    solver=CATBAL_SOLVER,
                    regmean_alpha=regmean_alpha,
                    kkt_rel_residual=meta['kkt_rel_residual'],
                    dead_dims=meta['dead_dims'],
                    initial_mean_loss=curve[0]['mean_loss'],
                    final_mean_loss=curve[-1]['mean_loss'],
                )

    with fast_runtime_context(devices):
        # ---------------- LEVEL 1: Entrance Projections ----------------
        l1_subs = _selected_sublayers(1)
        if l1_subs:
            def _collect_l1(model, device, part):
                if not part:
                    return {}
                block_s = model.get_submodule(block_name)
                d_in = block_s.get_submodule(l1_subs[0]).weight.shape[1]
                g_shared = [torch.zeros((d_in, d_in), dtype=torch.float64, device=device) for _ in range(num_experts)]
                with torch.no_grad():
                    if hasattr(block_s, 'input_layernorm') or hasattr(block_s, 'norm1'):
                        norm_mod = block_s.input_layernorm if hasattr(block_s, 'input_layernorm') else block_s.norm1
                        for row in part:
                            rid = row['id']
                            e = role_to_idx[row['role']]
                            xs1 = norm_mod(student_cached[rid]['h'].to(device))
                            n_tok = xs1.reshape(-1, xs1.shape[-1]).shape[0]
                            w_tok = sample_token_weights(block_family, rid, n_tok, token_meta)
                            accumulate_catbal_gram(g_shared[e], xs1, w_tok)
                    else:
                        slot = {}

                        def _pre_l1(_mod, args):
                            slot['x1'] = args[0].detach()
                            raise _StopSubmodule()

                        handle = block_s.get_submodule(l1_subs[0]).register_forward_pre_hook(_pre_l1)
                        try:
                            for row in part:
                                rid = row['id']
                                e = role_to_idx[row['role']]
                                slot.clear()
                                h_s, kw_s = prepare_block_kwargs(model, block, student_cached[rid], device)
                                try:
                                    block_s(h_s, **kw_s)
                                except _StopSubmodule:
                                    pass
                                if 'x1' not in slot:
                                    raise RuntimeError(f'Sublayer {block_name}.{l1_subs[0]} did not execute for {rid}')
                                xs1 = slot['x1']
                                n_tok = xs1.reshape(-1, xs1.shape[-1]).shape[0]
                                w_tok = sample_token_weights(block_family, rid, n_tok, token_meta)
                                accumulate_catbal_gram(g_shared[e], xs1, w_tok)
                        finally:
                            handle.remove()
                g_cpu = [g.cpu() for g in g_shared]
                return {sr: g_cpu for sr in l1_subs}

            l1_parts = _run_lanes(models, devices, executors, _collect_l1, shards)
            _solve_and_install_level(1, l1_subs, l1_parts)

        # ---------------- LEVEL 2: Exit Projection after Level-1 Update ----------------
        l2_subs = _selected_sublayers(2)
        if l2_subs:
            l2_sr = l2_subs[0]

            def _collect_l2(model, device, part):
                if not part:
                    return {}
                block_s = model.get_submodule(block_name)
                l2_mod = block_s.get_submodule(l2_sr)
                d_in = l2_mod.weight.shape[1]
                g_l = [torch.zeros((d_in, d_in), dtype=torch.float64, device=device) for _ in range(num_experts)]
                slot = {}

                def _pre_l2(_mod, args):
                    slot['x2'] = args[0].detach()
                    raise _StopSubmodule()

                handle = l2_mod.register_forward_pre_hook(_pre_l2)
                try:
                    with torch.no_grad():
                        for row in part:
                            rid = row['id']
                            e = role_to_idx[row['role']]
                            slot.clear()
                            h_s, kw_s = prepare_block_kwargs(model, block, student_cached[rid], device)
                            try:
                                block_s(h_s, **kw_s)
                            except _StopSubmodule:
                                pass
                            if 'x2' not in slot:
                                raise RuntimeError(f'Sublayer {block_name}.{l2_sr} did not execute for {rid}')
                            xs2 = slot['x2']
                            n_tok = xs2.reshape(-1, xs2.shape[-1]).shape[0]
                            w_tok = sample_token_weights(block_family, rid, n_tok, token_meta)
                            accumulate_catbal_gram(g_l[e], xs2, w_tok)
                finally:
                    handle.remove()
                return {l2_sr: [g.cpu() for g in g_l]}

            l2_parts = _run_lanes(models, devices, executors, _collect_l2, shards)
            _solve_and_install_level(2, l2_subs, l2_parts)

        # ---------------- LEVEL 3: MLP Entrance Projections after Level-1/2 Update ----------------
        l3_subs = _selected_sublayers(3)
        l4_subs = _selected_sublayers(4)
        xs3_cpu = {}
        if l3_subs or l4_subs:
            keep_xs3 = bool(l4_subs)

            def _collect_l3(model, device, part):
                if not part:
                    return {}, {}
                block_s = model.get_submodule(block_name)
                g_shared = None
                if l3_subs:
                    d_in = block_s.get_submodule(l3_subs[0]).weight.shape[1]
                    g_shared = [torch.zeros((d_in, d_in), dtype=torch.float64, device=device) for _ in range(num_experts)]
                slot = {}

                def _pre_mlp(_mod, args, kwargs):
                    slot['x3'] = (args[0] if args else kwargs['hidden_states']).detach()
                    raise _StopSubmodule()

                handle = block_s.mlp.register_forward_pre_hook(_pre_mlp, with_kwargs=True)
                xs3_part = {}
                try:
                    with torch.no_grad():
                        for row in part:
                            rid = row['id']
                            e = role_to_idx[row['role']]
                            slot.clear()
                            h_s, kw_s = prepare_block_kwargs(model, block, student_cached[rid], device)
                            try:
                                block_s(h_s, **kw_s)
                            except _StopSubmodule:
                                pass
                            if 'x3' not in slot:
                                raise RuntimeError(f'MLP {block_name}.mlp did not execute for {rid}')
                            xs3 = slot['x3']
                            if keep_xs3:
                                xs3_part[rid] = xs3.cpu()
                            if g_shared is not None:
                                n_tok = xs3.reshape(-1, xs3.shape[-1]).shape[0]
                                w_tok = sample_token_weights(block_family, rid, n_tok, token_meta)
                                accumulate_catbal_gram(g_shared[e], xs3, w_tok)
                finally:
                    handle.remove()
                grams_out = {sr: [g.cpu() for g in g_shared] for sr in l3_subs} if g_shared is not None else {}
                return grams_out, xs3_part

            l3_results = _run_lanes(models, devices, executors, _collect_l3, shards)
            l3_parts = [res[0] for res in l3_results]
            for _, xs_p in l3_results:
                xs3_cpu.update(xs_p)
            if l3_subs:
                _solve_and_install_level(3, l3_subs, l3_parts)

        # ---------------- LEVEL 4: MLP Exit Projection after Level-3 Update ----------------
        if l4_subs:
            l4_sr = l4_subs[0]

            def _collect_l4(model, device, part):
                if not part:
                    return {}
                block_s = model.get_submodule(block_name)
                l4_mod = block_s.get_submodule(l4_sr)
                d_in = l4_mod.weight.shape[1]
                g_l = [torch.zeros((d_in, d_in), dtype=torch.float64, device=device) for _ in range(num_experts)]
                slot = {}

                def _pre_l4(_mod, args):
                    slot['x4'] = args[0].detach()
                    raise _StopSubmodule()

                handle = l4_mod.register_forward_pre_hook(_pre_l4)
                try:
                    with torch.no_grad():
                        for row in part:
                            rid = row['id']
                            e = role_to_idx[row['role']]
                            slot.clear()
                            try:
                                block_s.mlp(xs3_cpu[rid].to(device))
                            except _StopSubmodule:
                                pass
                            if 'x4' not in slot:
                                raise RuntimeError(f'Sublayer {block_name}.{l4_sr} did not execute for {rid}')
                            xs4 = slot['x4']
                            n_tok = xs4.reshape(-1, xs4.shape[-1]).shape[0]
                            w_tok = sample_token_weights(block_family, rid, n_tok, token_meta)
                            accumulate_catbal_gram(g_l[e], xs4, w_tok)
                finally:
                    handle.remove()
                return {l4_sr: [g.cpu() for g in g_l]}

            l4_parts = _run_lanes(models, devices, executors, _collect_l4, shards)
            _solve_and_install_level(4, l4_subs, l4_parts)
        del xs3_cpu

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
        entry = {
            'step': step,
            'lr': None,
            'mean_loss': mean_val,
            'experts': exp_avg,
        }
        agg_curve.append(entry)
        event('modulefit_step', block=block_name, stage='linear', **entry)

    return {
        'stage': 'linear',
        'mode': f'hierarchical_{len(levels)}_level_catbal_regmeanpp',
        'solver': CATBAL_SOLVER,
        'objective': CATBAL_OBJECTIVE,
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
def eval_block_loss(models, devices, executors, *, block, student_cached, block_targets, token_meta, rows, roles):
    """Evaluate exact post-block Loss (token-class balanced + per-token relative MSE) without per-sample sync."""
    block_name = block['name']
    block_family = block['family']
    if rows and rows[0]['id'] in student_cached:
        configure_fast_block_attention(models, devices, block, student_cached[rows[0]['id']])
    num_experts = len(roles)
    num_lanes = len(models)
    role_to_idx = {r: i for i, r in enumerate(roles)}
    sample_counts = [sum(1 for r in rows if r['role'] == role) for role in roles]
    active_experts = [e for e, c in enumerate(sample_counts) if c > 0]
    if not active_experts:
        raise ValueError(f'At least one expert requires >= 1 calibration sample in {block_name}')
    shards = token_balanced_row_shards(rows, student_cached, num_lanes)

    with fast_runtime_context(devices):
        def _eval_shard(model, device, part):
            totals = torch.zeros(num_experts, dtype=torch.float64, device=device)
            if not part:
                return totals.cpu()
            with adapter.active_block(model, block_name):
                block_s = model.get_submodule(block_name)
                for row in part:
                    rid = row['id']
                    role = row['role']
                    e = role_to_idx[role]
                    h_s, kw_s = prepare_block_kwargs(model, block, student_cached[rid], device)
                    yt = block_targets[rid].to(device)
                    n_tok = yt.reshape(-1, yt.shape[-1]).shape[0]
                    w_tok = sample_token_weights(block_family, rid, n_tok, token_meta)
                    rel_w, _, _ = relative_weights(
                        yt, w_tok, block_name=block_name, role=role, sample_id=rid
                    )
                    out = output_tensor(block_s(h_s, **kw_s))
                    err = (out.float() - yt.float()).square().mean(dim=-1).reshape(-1) @ rel_w.to(device)
                    totals[e] += err.detach().to(torch.float64)
            return totals.cpu()

        parts = _run_lanes(models, devices, executors, _eval_shard, shards)
    total_vec = sum(parts, torch.zeros(num_experts, dtype=torch.float64))
    vals = [
        float(total_vec[e].item()) / float(sample_counts[e]) if sample_counts[e] > 0 else 0.0
        for e in range(num_experts)
    ]
    mean_val = sum(vals[e] for e in active_experts) / len(active_experts)
    return {'mean_loss': mean_val, 'experts': dict(zip(roles, vals))}


@torch.no_grad()
def _capture_student_submodule_inputs(models, devices, executors, block, submodule_rel, student_cached, rows):
    """Capture student inputs (and kwargs for attention) entering `block.<submodule_rel>`."""
    if rows and rows[0]['id'] in student_cached:
        configure_fast_block_attention(models, devices, block, student_cached[rows[0]['id']])
    num_lanes = len(models)
    shards = token_balanced_row_shards(rows, student_cached, num_lanes)

    with fast_runtime_context(devices):
        def _capture_shard(model, device, part):
            if not part:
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
                raise _StopSubmodule()

            handle = target_mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
            out = {}
            try:
                for row in part:
                    rid = row['id']
                    slot.clear()
                    h, kw = prepare_block_kwargs(model, block, student_cached[rid], device)
                    try:
                        block_mod(h, **kw)
                    except _StopSubmodule:
                        pass
                    if 'x' not in slot:
                        raise RuntimeError(f"Submodule {block['name']}.{submodule_rel} did not execute for {rid}")
                    out[rid] = (slot['x'], slot['kw'])
            finally:
                handle.remove()
            return out

        parts = _run_lanes(models, devices, executors, _capture_shard, shards)
    merged = {}
    for p in parts:
        merged.update(p)
    return merged


def sequence_routes(items, full, num_lanes):
    """Greedy length-balanced assignment of sequence samples across `num_lanes` devices."""
    if num_lanes <= 1:
        return [list(items)]
    lengths = [_seq_len(it['x']) for it in items]
    total = sum(lengths)
    squared = sum(t * t for t in lengths)
    loads = [0] * num_lanes
    buckets = [[] for _ in range(num_lanes)]
    indexed = sorted(enumerate(items), key=lambda pair: (-_seq_len(pair[1]['x']), pair[0]))
    for _, item in indexed:
        t = _seq_len(item['x'])
        lane = min(range(num_lanes), key=lambda l: (loads[l], l))
        buckets[lane].append(item)
        loads[lane] += t * squared + (t * t * total if full else 0)
    return buckets


def ffn_shards(expert_tensors, num_lanes):
    """Split concatenated per-expert token tensors `(xs, ys, ws)` evenly across `num_lanes` devices."""
    flat = [(expert_idx, xs, ys, ws) for expert_idx, (xs, ys, ws) in enumerate(expert_tensors) if len(xs) > 0]
    if num_lanes <= 1:
        return [[(e, xs, ys, ws) for e, xs, ys, ws in flat]]
    total_tokens = sum(len(xs) for _, xs, _, _ in flat)
    q, r = divmod(total_tokens, num_lanes)
    quotas = [q + (i < r) for i in range(num_lanes)]
    buckets = [[] for _ in range(num_lanes)]
    lane = 0
    rem_quota = quotas[0] if quotas else 0
    for e, xs, ys, ws in flat:
        offset = 0
        n = len(xs)
        while offset < n:
            while lane + 1 < num_lanes and rem_quota == 0:
                lane += 1
                rem_quota = quotas[lane]
            take = n - offset if rem_quota == 0 else min(n - offset, rem_quota)
            buckets[lane].append((
                e,
                xs.narrow(0, offset, take).contiguous(),
                ys.narrow(0, offset, take).contiguous(),
                ws.narrow(0, offset, take).contiguous(),
            ))
            offset += take
            rem_quota -= take
    return buckets


def _can_decompose_fast_block(mod: torch.nn.Module, submodule_path: str, selected_keys: set[str]) -> str | None:
    """Check if `mod` is a standard language or vision block with frozen pre/post norms for packed MLP execution."""
    if (
        hasattr(mod, 'input_layernorm')
        and hasattr(mod, 'post_attention_layernorm')
        and hasattr(mod, 'mlp')
        and getattr(mod, 'layer_type', getattr(mod, 'block_type', None)) in {'linear_attention', 'full_attention'}
    ):
        norm_params = {
            f'{submodule_path}.input_layernorm.{k}' for k, _ in mod.input_layernorm.named_parameters()
        } | {
            f'{submodule_path}.post_attention_layernorm.{k}' for k, _ in mod.post_attention_layernorm.named_parameters()
        }
        if not (norm_params & selected_keys):
            return 'language_block'
    if (
        hasattr(mod, 'norm1')
        and hasattr(mod, 'norm2')
        and hasattr(mod, 'attn')
        and hasattr(mod, 'mlp')
    ):
        norm_params = {
            f'{submodule_path}.norm1.{k}' for k, _ in mod.norm1.named_parameters()
        } | {
            f'{submodule_path}.norm2.{k}' for k, _ in mod.norm2.named_parameters()
        }
        if not (norm_params & selected_keys):
            return 'vision_block'
    return None


@torch.no_grad()
def build_packed_sequence_groups(
    mod: torch.nn.Module,
    items: list[dict],
    scales: list[float],
    *,
    stage_name: str,
    submodule_path: str,
    selected_keys: set[str],
    device,
    pack_target_tokens: int = DEFAULT_PACK_TARGET_TOKENS,
    pack_max_seqs: int = DEFAULT_PACK_MAX_SEQS,
    allow_fast_block: bool = True,
):
    """Move sequence items to `device` and pack into groups (`<= pack_target_tokens`, `<= pack_max_seqs`).

    On `stage_name == 'block'` for standard Qwen3.5 language/vision blocks, precomputes frozen
    `input_layernorm(x)` / `norm1(x)` ONCE before the 100-step loop and marks `fast_block_mode`
    so `post_attention_layernorm + mlp` / `norm2 + mlp` executes as ONE packed Tensor-Core GEMM per group.
    """
    fast_block_mode = (
        _can_decompose_fast_block(mod, submodule_path, selected_keys)
        if (stage_name == 'block' and allow_fast_block) else None
    )
    groups = []
    cur = []
    cur_tokens = 0
    for item in items:
        L = _seq_len(item['x'])
        if cur and (cur_tokens + L > pack_target_tokens or len(cur) >= pack_max_seqs):
            groups.append(_finalize_packed_group(mod, cur, scales, fast_block_mode, device))
            cur = []
            cur_tokens = 0
        cur.append(item)
        cur_tokens += L
    if cur:
        groups.append(_finalize_packed_group(mod, cur, scales, fast_block_mode, device))
    return groups, fast_block_mode


@torch.no_grad()
def _finalize_packed_group(mod, group_items, scales, fast_block_mode, device):
    seq_entries = []
    y_list = []
    w_scaled_list = []
    slices = []
    offset = 0
    for item in group_items:
        e = int(item['expert'])
        x = item['x'].to(device)
        kw = adapter.tree_to(item['kw'], device)
        y = item['y'].to(device)
        y_2d = y.reshape(-1, y.shape[-1])
        L = int(y_2d.shape[0])
        w_raw = item['w'].to(device=device, dtype=torch.float32)
        if int(w_raw.numel()) != L:
            raise ValueError(f'Packed group token/weight mismatch: {L} vs {w_raw.numel()}')
        y_list.append(y_2d)
        w_scaled_list.append(w_raw * float(scales[e]))
        slices.append((e, offset, offset + L, w_raw))
        offset += L

        if fast_block_mode == 'language_block':
            x_norm = mod.input_layernorm(x).contiguous()
            if getattr(mod, 'layer_type', getattr(mod, 'block_type', None)) == 'linear_attention':
                attn_kw = {
                    'cache_params': kw.get('past_key_values', None),
                    'attention_mask': kw.get('attention_mask', None),
                }
            else:
                rest_kw = {k: v for k, v in kw.items() if k not in _DECODER_EXPLICIT_KWARGS}
                attn_kw = dict(
                    attention_mask=kw.get('attention_mask', None),
                    position_ids=kw.get('position_ids', None),
                    past_key_values=kw.get('past_key_values', None),
                    position_embeddings=kw['position_embeddings'],
                    **rest_kw,
                )
            seq_entries.append((x.reshape(-1, x.shape[-1]), x_norm, attn_kw))
        elif fast_block_mode == 'vision_block':
            x_norm = mod.norm1(x).contiguous()
            seq_entries.append((x.reshape(-1, x.shape[-1]), x_norm, kw))
        else:
            seq_entries.append((x, kw))

    y_cat = torch.cat(y_list, dim=0).contiguous()
    w_scaled_cat = torch.cat(w_scaled_list, dim=0).contiguous()
    return {
        'seq_entries': seq_entries,
        'y_cat': y_cat,
        'w_scaled_cat': w_scaled_cat,
        'slices': slices,
    }


def _move_ffn_bucket(bucket, device):
    return [
        (int(e), xs.to(device), ys.to(device), ws.to(device=device, dtype=torch.float32))
        for e, xs, ys, ws in bucket
    ]


def eval_packed_or_ffn_shard(
    mod: torch.nn.Module,
    param_tuple: tuple[torch.nn.Parameter, ...],
    grad_flat: torch.Tensor | None,
    grad_views: list[torch.Tensor] | None,
    payloads,
    scales: list[float],
    num_experts: int,
    *,
    sequence_mode: bool,
    fast_block_mode: str | None,
    token_chunk: int,
    train: bool,
    device,
) -> torch.Tensor:
    """Execute one forward (+ grouped/chunked backward if `train`) over `payloads` with zero host sync."""
    totals = torch.zeros(num_experts, dtype=torch.float64, device=device)
    if train and grad_flat is not None:
        grad_flat.zero_()
    if not payloads:
        return totals

    with torch.set_grad_enabled(train):
        if sequence_mode:
            if fast_block_mode == 'language_block':
                is_lin = getattr(mod, 'layer_type', getattr(mod, 'block_type', None)) == 'linear_attention'
                attn_mod = mod.linear_attn if is_lin else mod.self_attn
                post_norm = mod.post_attention_layernorm
                mlp_mod = mod.mlp
                for grp in payloads:
                    m_list = []
                    for x2d, x_norm, attn_kw in grp['seq_entries']:
                        a_out = output_tensor(attn_mod(hidden_states=x_norm, **attn_kw))
                        m_list.append(x2d + a_out.reshape(-1, a_out.shape[-1]))
                    m_cat = m_list[0] if len(m_list) == 1 else torch.cat(m_list, dim=0)
                    del m_list
                    h_out = m_cat + mlp_mod(post_norm(m_cat))
                    del m_cat
                    tok_mse = (h_out.float() - grp['y_cat'].float()).square().mean(dim=-1)
                    del h_out
                    with torch.no_grad():
                        for exp_id, s0, s1, w_raw in grp['slices']:
                            totals[exp_id] += (tok_mse.narrow(0, s0, s1 - s0) @ w_raw).detach().to(torch.float64)
                    if train:
                        grp_loss = tok_mse @ grp['w_scaled_cat']
                        partials = torch.autograd.grad(grp_loss, param_tuple)
                        for gv, p_grad in zip(grad_views, partials):
                            gv.add_(p_grad.float())
                    del tok_mse
            elif fast_block_mode == 'vision_block':
                attn_mod = mod.attn
                post_norm = mod.norm2
                mlp_mod = mod.mlp
                for grp in payloads:
                    m_list = []
                    for x2d, x_norm, attn_kw in grp['seq_entries']:
                        a_out = output_tensor(attn_mod(x_norm, **attn_kw))
                        m_list.append(x2d + a_out.reshape(-1, a_out.shape[-1]))
                    m_cat = m_list[0] if len(m_list) == 1 else torch.cat(m_list, dim=0)
                    del m_list
                    h_out = m_cat + mlp_mod(post_norm(m_cat))
                    del m_cat
                    tok_mse = (h_out.float() - grp['y_cat'].float()).square().mean(dim=-1)
                    del h_out
                    with torch.no_grad():
                        for exp_id, s0, s1, w_raw in grp['slices']:
                            totals[exp_id] += (tok_mse.narrow(0, s0, s1 - s0) @ w_raw).detach().to(torch.float64)
                    if train:
                        grp_loss = tok_mse @ grp['w_scaled_cat']
                        partials = torch.autograd.grad(grp_loss, param_tuple)
                        for gv, p_grad in zip(grad_views, partials):
                            gv.add_(p_grad.float())
                    del tok_mse
            else:
                for grp in payloads:
                    y_cat = grp['y_cat']
                    w_scaled_cat = grp['w_scaled_cat']
                    for (x, kw), (exp_id, s0, s1, w_raw) in zip(grp['seq_entries'], grp['slices']):
                        o = output_tensor(mod(x, **kw)).reshape(-1, y_cat.shape[-1])
                        y_slice = y_cat.narrow(0, s0, s1 - s0)
                        tok_mse = (o.float() - y_slice.float()).square().mean(dim=-1)
                        del o
                        with torch.no_grad():
                            totals[exp_id] += (tok_mse @ w_raw).detach().to(torch.float64)
                        if train:
                            seq_loss = tok_mse @ w_scaled_cat.narrow(0, s0, s1 - s0)
                            partials = torch.autograd.grad(seq_loss, param_tuple, allow_unused=True)
                            for gv, p_grad in zip(grad_views, partials):
                                if p_grad is not None:
                                    gv.add_(p_grad.float())
                        del tok_mse
        else:
            for e, xs, ys, ws in payloads:
                for x_c, y_c, w_c in zip(xs.split(token_chunk), ys.split(token_chunk), ws.split(token_chunk)):
                    out = output_tensor(mod(x_c))
                    err = (out.float() - y_c.float()).square().mean(dim=-1) @ w_c
                    totals[e] += err.detach().to(torch.float64)
                    if train:
                        partials = torch.autograd.grad(err * float(scales[e]), param_tuple)
                        for gv, p_grad in zip(grad_views, partials):
                            gv.add_(p_grad.float())
    return totals


def fit_stage(
    models,
    devices,
    executors,
    *,
    block_name,
    submodule_path,
    selected_keys,
    stage_name,
    buckets,
    roles,
    sample_counts,
    steps,
    initial_lr,
    decay_every,
    multiplier,
    token_chunk,
    pack_target_tokens=DEFAULT_PACK_TARGET_TOKENS,
    pack_max_seqs=DEFAULT_PACK_MAX_SEQS,
    custom_modules=None,
):
    """Jointly optimize selected 2D parameters of `submodule_path` across `models`/`devices`."""
    num_experts = len(roles)
    active_experts = [e for e, c in enumerate(sample_counts) if c > 0]
    if not active_experts:
        raise ValueError(f'At least one expert requires >= 1 calibration sample for modulefit ({sample_counts})')
    num_active = len(active_experts)
    sequence_mode = stage_name != 'ffn'

    lane_modules = custom_modules if custom_modules is not None else [m.get_submodule(submodule_path) for m in models]
    lane_params = []
    for mod in lane_modules:
        p_dict = {
            k: p for k, p in mod.named_parameters()
            if p.ndim in (2, 3) and f'{submodule_path}.{k}' in selected_keys
        }
        lane_params.append(p_dict)

    param_names = list(lane_params[0].keys())
    if not param_names:
        return {'stage': stage_name, 'skipped': 'no_selected_2d_parameters'}

    lane_param_lists = [[p_dict[k] for k in param_names] for p_dict in lane_params]
    lane_param_tuples = [tuple(plist) for plist in lane_param_lists]

    master_device = devices[0]
    master_list = [
        torch.nn.Parameter(lane_params[0][k].detach().to(device=master_device, dtype=torch.float32).clone())
        for k in param_names
    ]
    adam = torch.optim.Adam(master_list, lr=initial_lr, foreach=True)

    total_numel = sum(m.numel() for m in master_list)
    lane_grad_flats = []
    lane_grad_views = []
    for lane_idx, dev in enumerate(devices):
        gf = torch.zeros((total_numel,), dtype=torch.float32, device=dev)
        views = []
        offset = 0
        for p in lane_param_lists[lane_idx]:
            n_el = p.numel()
            views.append(gf.narrow(0, offset, n_el).view_as(p))
            offset += n_el
        lane_grad_flats.append(gf)
        lane_grad_views.append(views)

    scales = [1.0 / (num_active * float(c)) if c > 0 else 0.0 for c in sample_counts]

    with fast_runtime_context(devices):
        allow_fast_block = not _is_qwen_moe(models[0])

        def _prepare_lane(_model, device, lane_idx):
            if sequence_mode:
                return build_packed_sequence_groups(
                    lane_modules[lane_idx],
                    buckets[lane_idx],
                    scales,
                    stage_name=stage_name,
                    submodule_path=submodule_path,
                    selected_keys=selected_keys,
                    device=device,
                    pack_target_tokens=pack_target_tokens,
                    pack_max_seqs=pack_max_seqs,
                    allow_fast_block=allow_fast_block,
                )
            return _move_ffn_bucket(buckets[lane_idx], device), None

        prepared = _run_lanes(models, devices, executors, _prepare_lane, list(range(len(models))))
        device_buckets = [p[0] for p in prepared]
        fast_block_modes = [p[1] for p in prepared]

        for plist in lane_param_lists:
            for p in plist:
                p.requires_grad_(True)

        curve = []
        started = time.perf_counter()
        try:
            for step in range(steps + 1):
                train = step < steps
                lr = update_lr(initial_lr, step, decay_every, multiplier) if train else None

                def _eval_lane(_model, device, lane_idx):
                    tot = eval_packed_or_ffn_shard(
                        lane_modules[lane_idx],
                        lane_param_tuples[lane_idx],
                        lane_grad_flats[lane_idx] if train else None,
                        lane_grad_views[lane_idx] if train else None,
                        device_buckets[lane_idx],
                        scales,
                        num_experts,
                        sequence_mode=sequence_mode,
                        fast_block_mode=fast_block_modes[lane_idx],
                        token_chunk=token_chunk,
                        train=train,
                        device=device,
                    )
                    return tot.cpu()

                lane_totals = _run_lanes(models, devices, executors, _eval_lane, list(range(len(models))))
                total_loss_vec = sum(lane_totals, torch.zeros(num_experts, dtype=torch.float64))
                vals = [
                    float(total_loss_vec[e].item()) / float(sample_counts[e]) if sample_counts[e] > 0 else 0.0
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
                    event('modulefit_step', block=block_name, stage=stage_name, **entry)

                if train:
                    for group in adam.param_groups:
                        group['lr'] = lr
                    g_master = lane_grad_flats[0]
                    for lane_idx in range(1, len(models)):
                        g_master.add_(lane_grad_flats[lane_idx].to(device=master_device, dtype=torch.float32))
                    if not bool(torch.isfinite(g_master).all()):
                        raise FloatingPointError(f'Non-finite ModuleFit {stage_name} gradient in {block_name} at step {step}')
                    for m_param, gv in zip(master_list, lane_grad_views[0]):
                        m_param.grad = gv
                    adam.step()
                    for m_param in master_list:
                        m_param.grad = None
                    with torch.no_grad():
                        if hasattr(torch, '_foreach_copy_'):
                            torch._foreach_copy_(lane_param_lists[0], master_list)
                            for lane_idx in range(1, len(models)):
                                src_on_dev = [p.to(device=devices[lane_idx]) for p in lane_param_lists[0]]
                                torch._foreach_copy_(lane_param_lists[lane_idx], src_on_dev)
                        else:
                            for p_dst, p_src in zip(lane_param_lists[0], master_list):
                                p_dst.copy_(p_src)
                            for lane_idx in range(1, len(models)):
                                for p_dst, p_src in zip(lane_param_lists[lane_idx], lane_param_lists[0]):
                                    p_dst.copy_(p_src.to(device=devices[lane_idx]))
        finally:
            for plist in lane_param_lists:
                for p in plist:
                    p.requires_grad_(False)
            del device_buckets, lane_grad_flats, lane_grad_views

    return {
        'stage': stage_name,
        'objective': OBJECTIVE,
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


def refine_block(
    models,
    devices,
    executors,
    *,
    block,
    student_cached,
    teacher_targets,
    token_meta,
    rows,
    roles,
    mf_cfg,
    regmean_alpha=0.3,
    readers=None,
    steps_override=None,
):
    """Execute hierarchical CatBal RegMean++ Linear -> Attention Fit -> FFN Fit -> Block Fit on `block`."""
    if isinstance(teacher_targets, dict):
        teacher_bundle = teacher_targets
        attn_targets = teacher_bundle['attn']
        mlp_targets = teacher_bundle['mlp']
        block_targets = teacher_bundle['block']
    else:
        attn_targets, mlp_targets, block_targets = teacher_targets

    block_name = block['name']
    block_family = block['family']
    if rows and rows[0]['id'] in student_cached:
        configure_fast_block_attention(models, devices, block, student_cached[rows[0]['id']])
    block_mod0 = models[0].get_submodule(block_name)
    branch = attention_branch_name(block_mod0)
    full = branch in {'self_attn', 'attn'}
    selected_keys = set(block['linear_keys'])
    role_to_idx = {r: i for i, r in enumerate(roles)}
    sample_counts = [sum(1 for r in rows if r['role'] == role) for role in roles]
    steps = steps_override if steps_override is not None else mf_cfg['steps']
    stages = list(mf_cfg['stages'])
    pack_target_tokens = mf_cfg.get('pack_target_tokens', DEFAULT_PACK_TARGET_TOKENS)
    pack_max_seqs = mf_cfg.get('pack_max_seqs', DEFAULT_PACK_MAX_SEQS)
    num_lanes = len(models)
    stage_reports = {}

    has_linear = 'linear' in stages
    has_comp = (('attention' in stages and branch is not None) or ('ffn' in stages))
    has_block = 'block' in stages

    with ExitStack() as offload_stack:
        for m in models:
            offload_stack.enter_context(adapter.active_block(m, block_name))

        prog_before = eval_block_loss(
            models, devices, executors,
            block=block, student_cached=student_cached, block_targets=block_targets,
            token_meta=token_meta, rows=rows, roles=roles,
        )
        prog_after_linear = None
        prog_after_attn_ffn = None
        prog_after_block = None

        for stage_name in stages:
            if stage_name == 'linear':
                if readers is None:
                    raise ValueError("Hierarchical 'linear' stage requires `readers`")
                stage_reports['linear'] = fit_linear_hierarchical(
                    models, devices, executors,
                    block=block,
                    selected_keys=selected_keys,
                    student_cached=student_cached,
                    token_meta=token_meta,
                    rows=rows,
                    roles=roles,
                    readers=readers,
                    regmean_alpha=regmean_alpha,
                )
                if has_comp or not has_block:
                    prog_after_linear = eval_block_loss(
                        models, devices, executors,
                        block=block, student_cached=student_cached, block_targets=block_targets,
                        token_meta=token_meta, rows=rows, roles=roles,
                    )

            elif stage_name == 'attention':
                if branch is None:
                    stage_reports['attention'] = {'stage': 'attention', 'skipped': 'no_attention_submodule'}
                    continue
                captured = _capture_student_submodule_inputs(
                    models, devices, executors, block, branch, student_cached, rows
                )
                seq_items = []
                for row in rows:
                    rid = row['id']
                    x_cpu, kw_cpu = captured[rid]
                    y_cpu = attn_targets[rid]
                    n_tok = y_cpu.reshape(-1, y_cpu.shape[-1]).shape[0]
                    w_tok = sample_token_weights(block_family, rid, n_tok, token_meta)
                    rel_w, _, _ = relative_weights(
                        y_cpu, w_tok, block_name=block_name, role=row['role'], sample_id=rid
                    )
                    seq_items.append({
                        'expert': role_to_idx[row['role']],
                        'x': x_cpu,
                        'kw': kw_cpu,
                        'y': y_cpu,
                        'w': rel_w,
                    })
                buckets = sequence_routes(seq_items, full=full, num_lanes=num_lanes)
                stage_reports['attention'] = fit_stage(
                    models, devices, executors,
                    block_name=block_name,
                    submodule_path=f'{block_name}.{branch}',
                    selected_keys=selected_keys,
                    stage_name='attention',
                    buckets=buckets,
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
                del captured, seq_items, buckets

            elif stage_name == 'ffn':
                is_merger = (block_family == 'merger')
                cap_rel = 'linear_fc1' if is_merger else 'mlp'
                captured = _capture_student_submodule_inputs(
                    models, devices, executors, block, cap_rel, student_cached, rows
                )
                per_expert = []
                for role in roles:
                    role_rows = [r for r in rows if r['role'] == role]
                    if not role_rows:
                        per_expert.append((torch.empty((0, 1)), torch.empty((0, 1)), torch.empty((0,))))
                        continue
                    xs_list, ys_list, ws_list = [], [], []
                    for row in role_rows:
                        rid = row['id']
                        x_cpu, _ = captured[rid]
                        y_cpu = mlp_targets[rid]
                        x_2d = x_cpu.reshape(-1, x_cpu.shape[-1])
                        y_2d = y_cpu.reshape(-1, y_cpu.shape[-1])
                        w_tok = sample_token_weights(block_family, rid, y_2d.shape[0], token_meta)
                        rel_w, _, _ = relative_weights(
                            y_2d, w_tok, block_name=block_name, role=role, sample_id=rid
                        )
                        xs_list.append(x_2d)
                        ys_list.append(y_2d)
                        ws_list.append(rel_w)
                    per_expert.append((
                        torch.cat(xs_list, dim=0).contiguous(),
                        torch.cat(ys_list, dim=0).contiguous(),
                        torch.cat(ws_list, dim=0).contiguous(),
                    ))
                buckets = ffn_shards(per_expert, num_lanes=num_lanes)
                custom_mods = [_MergerFFN(m.get_submodule(block_name)) for m in models] if is_merger else None
                sub_path = block_name if is_merger else f'{block_name}.mlp'
                stage_reports['ffn'] = fit_stage(
                    models, devices, executors,
                    block_name=block_name,
                    submodule_path=sub_path,
                    selected_keys=selected_keys,
                    stage_name='ffn',
                    buckets=buckets,
                    roles=roles,
                    sample_counts=sample_counts,
                    steps=steps,
                    initial_lr=mf_cfg['lr'],
                    decay_every=mf_cfg['lr_decay_every'],
                    multiplier=mf_cfg['lr_multiplier'],
                    token_chunk=mf_cfg['token_chunk'],
                    pack_target_tokens=pack_target_tokens,
                    pack_max_seqs=pack_max_seqs,
                    custom_modules=custom_mods,
                )
                del captured, per_expert, buckets

            elif stage_name == 'block':
                seq_items = []
                for row in rows:
                    rid = row['id']
                    h_cpu, kw_cpu = prepare_block_kwargs(models[0], block, student_cached[rid], 'cpu')
                    y_cpu = block_targets[rid]
                    n_tok = y_cpu.reshape(-1, y_cpu.shape[-1]).shape[0]
                    w_tok = sample_token_weights(block_family, rid, n_tok, token_meta)
                    rel_w, _, _ = relative_weights(
                        y_cpu, w_tok, block_name=block_name, role=row['role'], sample_id=rid
                    )
                    seq_items.append({
                        'expert': role_to_idx[row['role']],
                        'x': h_cpu,
                        'kw': kw_cpu,
                        'y': y_cpu,
                        'w': rel_w,
                    })
                buckets = sequence_routes(seq_items, full=full, num_lanes=num_lanes)
                blk_rep = fit_stage(
                    models, devices, executors,
                    block_name=block_name,
                    submodule_path=block_name,
                    selected_keys=selected_keys,
                    stage_name='block',
                    buckets=buckets,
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
                del seq_items, buckets

        if has_comp and not has_block:
            prog_after_attn_ffn = eval_block_loss(
                models, devices, executors,
                block=block, student_cached=student_cached, block_targets=block_targets,
                token_meta=token_meta, rows=rows, roles=roles,
            )

        final_params = dict(models[0].named_parameters())
        final_values = {
            key: finite(final_params[key].detach().to(device='cpu', dtype=torch.bfloat16).contiguous(), key)
            for key in block['linear_keys']
        }

    checkpoints = [p['mean_loss'] for p in (prog_before, prog_after_linear, prog_after_attn_ffn, prog_after_block) if p is not None]
    monotonic_down = all(b <= a for a, b in zip(checkpoints, checkpoints[1:]))
    stage_reports['block_progression'] = {
        'before_opt': prog_before,
        'after_linear': prog_after_linear,
        'after_attn_ffn': prog_after_attn_ffn,
        'after_block': prog_after_block,
        'monotonic_down': monotonic_down,
    }
    event(
        'modulefit_block_progression',
        block=block_name,
        before_opt=prog_before['mean_loss'],
        after_linear=prog_after_linear['mean_loss'] if prog_after_linear is not None else None,
        after_attn_ffn=prog_after_attn_ffn['mean_loss'] if prog_after_attn_ffn is not None else None,
        after_block=prog_after_block['mean_loss'] if prog_after_block is not None else None,
        monotonic_down=monotonic_down,
    )

    return final_values, stage_reports


# Backward-compatible alias
refine_language_block = refine_block
