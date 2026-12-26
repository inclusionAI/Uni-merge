"""Shared CADS settings for the stdlib-only planner and numerical backend."""
from __future__ import annotations

import math
import sys
from typing import Any

METHODS = ('cads-flow', 'cads-flow-irls', 'calibflow')
GENERAL_ROLE = '__general_anchor__'
COLLECTION_DEFAULTS = {
    'gram_mode': 'paper_prompt_norm', 'max_positions_per_prompt': 32,
    'anchor_mode': 'expert_native', 'anchor_model': None,
    'visual_policy': 'exclude_text_only',
}
DEFAULT_STEP1: dict[str, Any] = {
    'mode': 'step1', 'alpha_center': 0.50, 'alpha_gain': 0.65, 'alpha_min': 0.32,
    'alpha_max': 0.66, 'conflict_beta': 0.08, 'irls_gamma': 0.0,
    'w_min': 0.90, 'w_max': 1.18, 'time_horizon': 2.5, 'dim_scaled': True,
}
DEFAULT_IRLS: dict[str, Any] = {
    'mode': 'irls', 'alpha_center': 0.42, 'alpha_gain': 0.75, 'alpha_min': 0.24,
    'alpha_max': 0.62, 'conflict_beta': 0.0, 'irls_gamma': 0.85,
    'w_min': 0.84, 'w_max': 1.26, 'time_horizon': 2.5, 'dim_scaled': True,
}
DEFAULT_CALIBFLOW: dict[str, Any] = {
    **DEFAULT_IRLS, 'mode': 'calibflow', 'reweight_mode': 'smooth_tanh',
    'gamma_max': math.log(1.26), 'tau': 2.0, 'min_scale': 0.25,
    'init_mode': 'sum', 'trust_cap': 0.0, 'moe_lambda_ratio': 1.0,
    'lambda_gen': 0.0, 'general_data': None, 'general_samples': 256, 'gram_cache_dir': None,
}
_LEGACY = frozenset(DEFAULT_STEP1) | frozenset(COLLECTION_DEFAULTS) | {'gram_cache_dir'}
_ALLOWED = _LEGACY | frozenset(DEFAULT_CALIBFLOW)


def default_settings(method: str) -> dict[str, Any]:
    if method == 'calibflow':
        # Resolve the implicit carrier once the Base path is available.
        options = COLLECTION_DEFAULTS | DEFAULT_CALIBFLOW
        del options['anchor_mode']
        return options
    return COLLECTION_DEFAULTS | (DEFAULT_IRLS if method == 'cads-flow-irls' else DEFAULT_STEP1)


def validate_settings(cfg: Any) -> None:
    if not isinstance(cfg, dict):
        raise ValueError('cads_flow settings must be a dict')
    calibflow = cfg.get('mode') == 'calibflow'
    bad = set(cfg) - (_ALLOWED if calibflow else _LEGACY)
    if bad:
        raise ValueError(f'unknown cads_flow settings: {sorted(bad)}')
    if cfg.get('mode', 'step1') not in ('step1', 'irls', 'calibflow'):
        raise ValueError(f"unsupported cads_flow mode: {cfg.get('mode')}")
    if cfg.get('gram_mode', 'paper_prompt_norm') not in ('paper_prompt_norm', 'pooled_all_token'):
        raise ValueError('invalid cads_flow.gram_mode')
    positions = cfg.get('max_positions_per_prompt', 32)
    if type(positions) is not int or positions < 1:
        raise ValueError('cads_flow.max_positions_per_prompt must be a positive integer')
    if cfg.get('visual_policy', 'exclude_text_only') not in ('exclude_text_only', 'weight_only', 'freeze_vision', 'include_all', 'freeze_base'):
        raise ValueError('invalid cads_flow.visual_policy')
    anchor = cfg.get('anchor_model')
    if anchor is not None and (not isinstance(anchor, str) or not anchor):
        raise ValueError('cads_flow.anchor_model must be a checkpoint path')
    expected_mode = 'anchor' if anchor else 'expert_native'
    if cfg.get('anchor_mode', expected_mode) != expected_mode:
        raise ValueError('cads_flow.anchor_mode and anchor_model disagree')
    for name in ('general_data', 'gram_cache_dir'):
        path = cfg.get(name)
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise ValueError(f'{name} must be a nonempty path')
    if cfg.get('gram_cache_dir') and not anchor and (not calibflow or cfg.get('anchor_mode') == 'expert_native'):
        raise ValueError('--cads-gram-cache requires a frozen anchor')
    if calibflow:
        if cfg.get('reweight_mode', 'smooth_tanh') not in ('smooth_tanh', 'hard_clip', 'none'):
            raise ValueError('invalid reweight_mode')
        if cfg.get('init_mode', 'sum') not in ('sum', 'mean', 'zero'):
            raise ValueError('invalid init_mode')
        for name in ('lambda_gen', 'gamma_max', 'tau', 'min_scale', 'trust_cap', 'moe_lambda_ratio'):
            value = cfg.get(name, DEFAULT_CALIBFLOW[name])
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if cfg.get('gamma_max', 0) > math.log(sys.float_info.max) or not cfg.get('tau', 2) or not cfg.get('min_scale', .25):
            raise ValueError('invalid smooth IRLS parameters')
        if cfg.get('lambda_gen', 0) > 0 and not cfg.get('general_data'):
            raise ValueError('lambda_gen > 0 requires --general-data')
        samples = cfg.get('general_samples', 256)
        if type(samples) is not int or samples < 1:
            raise ValueError('general_samples must be a positive integer')
    for k in ('alpha_center', 'alpha_gain', 'alpha_min', 'alpha_max',
              'conflict_beta', 'irls_gamma', 'w_min', 'w_max', 'time_horizon'):
        if k in cfg and (type(cfg[k]) not in (int, float) or not math.isfinite(cfg[k])):
            raise ValueError(f'cads_flow.{k} must be finite')
    if not (0.0 <= cfg.get('alpha_min', 0.0) <= cfg.get('alpha_max', 1.0) <= 1.0):
        raise ValueError('invalid cads_flow alpha bounds')
    lo, hi = (0., 1.) if calibflow else (cfg.get('alpha_min', 0.), cfg.get('alpha_max', 1.))
    if 'alpha_center' in cfg and not lo <= cfg['alpha_center'] <= hi:
        raise ValueError('cads_flow.alpha_center outside bounds')
    if any(cfg.get(k, 0.) < 0 for k in ('alpha_gain', 'conflict_beta', 'irls_gamma')):
        raise ValueError('cads_flow gains must be nonnegative')
    if not (0.0 < cfg.get('w_min', 0.5) <= cfg.get('w_max', 2.0)):
        raise ValueError('invalid cads_flow weight bounds')
    horizon = cfg.get('time_horizon', 2.5)
    if horizon < 0.0 or (not calibflow and horizon == 0.0):
        raise ValueError('cads_flow.time_horizon must be nonnegative' if calibflow else
                         'cads_flow.time_horizon must be positive')
    if 'dim_scaled' in cfg and not isinstance(cfg['dim_scaled'], bool):
        raise ValueError('cads_flow.dim_scaled must be bool')


def resolve_settings(settings: dict[str, Any] | None, method: str, *, base_path=None) -> dict[str, Any]:
    out = default_settings(method)
    raw = (settings or {}).get('cads_flow')
    if raw is not None:
        if not isinstance(raw, dict):
            raise ValueError('cads_flow settings must be a dict')
        if raw.get('anchor_model'):
            out['anchor_mode'] = 'anchor'
        if raw.get('mode', out['mode']) != out['mode']:
            raise ValueError('cads_flow.mode disagrees with method')
        out.update(raw)
    if (method == 'calibflow' and base_path and out.get('anchor_model') is None
            and out.get('anchor_mode', 'anchor') == 'anchor'):
        out.update(anchor_model=str(base_path), anchor_mode='anchor')
    validate_settings(out)
    return out
