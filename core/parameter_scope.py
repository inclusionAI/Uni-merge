"""Per-baseline declarative parameter-selection policy; no torch/model loading required."""
import hashlib
import json
import os
from pathlib import Path
import re
import struct

CONFIGS_DIR = Path(__file__).resolve().parents[1] / 'configs'
DEFAULT_SCOPE = 'with-vision'
FLOAT_DTYPES = {'F64', 'F32', 'F16', 'BF16'}
TOKEN_EMBEDDING = 'model.language_model.embed_tokens.weight'
TOKEN_EMBEDDINGS = frozenset((TOKEN_EMBEDDING, 'model.embed_tokens.weight'))
VOCAB_WEIGHTS = frozenset((*TOKEN_EMBEDDINGS, 'lm_head.weight'))

METHOD_ALIASES = {
    'task-arithmetic': 'ta',
    'regmean++': 'regmean-plusplus',
    'module-fit': 'modulefit',
    'cads': 'cads-flow',
    'cads-step1': 'cads-flow',
    'cads-flow-v2': 'calibflow',
    'cads-irls': 'cads-flow-irls',
    'empp': 'expert-merging-plus',
    'em++': 'expert-merging-plus',
    'expert-merging++': 'expert-merging-plus',
    'poe': 'poe-ebm',
    'svc': 'ta-svc',
    'csp': 'ta-csp',
}
REMOVED_SCOPES = {'old', 'test', 'no-vision'}


def canonical_method(method='mean'):
    m = str(method or 'mean').lower()
    return METHOD_ALIASES.get(m, m)


def validate(p):
    if not isinstance(p, dict) or p.get('schema_version') != 1:
        raise ValueError('Unsupported parameter scope schema_version')
    if 'profile' in p:
        raise ValueError('Legacy profile field is no longer supported in parameter scope JSON')
    if p.get('excluded_policy') != 'base':
        raise ValueError('Unsupported excluded_policy')
    if p.get('non_solver_policy') not in {'mean_delta', 'sum_delta', 'expert_mean'}:
        raise ValueError('Unsupported non_solver_policy: ' + str(p.get('non_solver_policy')))
    if p.get('solver_ndim', 2) != 2:
        raise ValueError('Unsupported solver_ndim')
    for pattern in (
        list(p.get('include_regex', []))
        + list(p.get('exclude_regex', []))
        + list(p.get('modulefit_blocks', []))
        + list(p.get('slice_3d_regex', []))
    ):
        re.compile(pattern)
    if 'slice_3d_regex' in p and (not isinstance(p['slice_3d_regex'], list) or any(not isinstance(x, str) for x in p['slice_3d_regex'])):
        raise ValueError('slice_3d_regex must be a list of regex strings')
    if 'modulefit_stages' in p:
        stages = p['modulefit_stages']
        valid_all = ('linear', 'attention', 'ffn', 'block')
        if (
            not isinstance(stages, list)
            or not stages
            or any(s not in valid_all for s in stages)
            or stages != [s for s in valid_all if s in stages]
        ):
            raise ValueError('Invalid modulefit_stages in parameter scope JSON')
    if not isinstance(p.get('exclude_prefixes', []), list):
        raise ValueError('exclude_prefixes must be a list')
    if 'expert_mean_keys' in p and not isinstance(p['expert_mean_keys'], list):
        raise ValueError('expert_mean_keys must be a list')
    return p


def preset(name=DEFAULT_SCOPE, method='mean'):
    if str(name) in REMOVED_SCOPES:
        raise ValueError('Unknown parameter scope: ' + str(name))
    m = canonical_method(method)
    builtin_dir = CONFIGS_DIR / str(name)
    custom_path = Path(str(name))
    if builtin_dir.is_dir():
        target = builtin_dir / f'{m}.json'
        if not target.is_file():
            raise ValueError(f'Missing scope file for baseline {m} in {builtin_dir}')
        return validate(json.loads(target.read_text(encoding='utf-8')))
    if custom_path.is_dir():
        target = custom_path / f'{m}.json'
        if not target.is_file():
            raise ValueError(f'Missing scope file for baseline {m} in {custom_path}')
        return validate(json.loads(target.read_text(encoding='utf-8')))
    if str(name).endswith('.json') and custom_path.is_file():
        return validate(json.loads(custom_path.read_text(encoding='utf-8')))
    raise ValueError('Unknown parameter scope: ' + str(name))


def policy(method='mean'):
    if 'MERGE_PARAMETER_SCOPE_JSON' in os.environ:
        return validate(json.loads(os.environ['MERGE_PARAMETER_SCOPE_JSON']))
    return preset(DEFAULT_SCOPE, method)


def activate(value):
    validate(value)
    os.environ['MERGE_PARAMETER_SCOPE_JSON'] = json.dumps(value, sort_keys=True)


def selected(key, spec):
    p = policy()
    return (
        spec['dtype'] in FLOAT_DTYPES
        and not any(key.startswith(x) for x in p.get('exclude_prefixes', []))
        and any(re.match(x, key) for x in p.get('include_regex', ['.*']))
        and not any(re.match(x, key) for x in p.get('exclude_regex', []))
    )


def is_sliced_3d(key, spec, pol=None):
    p = policy() if pol is None else pol
    pats = p.get('slice_3d_regex') or []
    if not pats:
        return False
    shape = spec.get('shape') or ()
    return (
        len(shape) == 3
        and spec['dtype'] in FLOAT_DTYPES
        and not any(key.startswith(x) for x in p.get('exclude_prefixes', []))
        and any(re.match(x, key) for x in p.get('include_regex', ['.*']))
        and not any(re.match(x, key) for x in p.get('exclude_regex', []))
        and any(re.match(x, key) for x in pats)
    )


def manifest(specs):
    p = policy()
    chosen = sorted(k for k, s in specs.items() if selected(k, s))
    expert_mean_set = set(p.get('expert_mean_keys', ()))
    expert_mean = [k for k in chosen if k in expert_mean_set]
    ndim = p.get('solver_ndim', 2)
    sliced_3d = [k for k in chosen if k not in expert_mean_set and is_sliced_3d(k, specs[k], p)]
    sliced_set = set(sliced_3d)
    solver = [k for k in chosen if k not in expert_mean_set and k not in sliced_set and len(specs[k]['shape']) == ndim]
    result = {
        'policy': p,
        'policy_sha256': hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest(),
        'solver_names': solver,
        'expert_mean_names': expert_mean,
        'average_names': [k for k in chosen if k not in set(solver) and k not in sliced_set],
        'base_names': sorted(set(specs) - set(chosen)),
    }
    if sliced_3d:
        result['sliced_3d_names'] = sliced_3d
    return result


def embedding_average_scope(scope, weights=None):
    pol = scope.get('policy', {})
    keys = set(pol.get('expert_mean_keys', ()) if weights is None else weights)
    moved = keys.intersection(scope['solver_names'])
    if not moved:
        return scope
    return dict(
        scope,
        solver_names=[k for k in scope['solver_names'] if k not in moved],
        average_names=sorted({*scope.get('average_names', ()), *moved}),
    )


def _safetensors_header(path):
    """Read and validate the JSON header of one safetensors file."""
    path = Path(path)
    with path.open('rb') as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError('Truncated safetensors file: ' + str(path))
        size = struct.unpack('<Q', raw)[0]
        if not 0 < size <= min(64 * 1024 * 1024, path.stat().st_size - 8):
            raise ValueError('Invalid safetensors header size: ' + str(path))
        header = json.loads(f.read(size))
    if not isinstance(header, dict):
        raise ValueError('Invalid safetensors header: ' + str(path))
    header.pop('__metadata__', None)
    return header


def checkpoint_manifest(base):
    root = Path(base)
    indexes = sorted(root.glob('*.safetensors.index.json'))
    if len(indexes) > 1:
        raise ValueError('Multiple safetensors indexes in checkpoint: ' + str(root))
    weight_map = None
    if indexes:
        weight_map = json.loads(indexes[0].read_text()).get('weight_map')
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError('Invalid or empty safetensors weight map: ' + str(indexes[0]))
        files = sorted(set(weight_map.values()))
    else:
        files = sorted(p.name for p in root.glob('*.safetensors'))
    if not files:
        raise FileNotFoundError('No safetensors weights in checkpoint: ' + str(root))
    specs = {}
    for file in files:
        header = _safetensors_header(root / file)
        if weight_map is not None:
            mismatched = sorted(k for k in header if weight_map.get(k) != file)
            if mismatched:
                raise ValueError('Checkpoint index/header mismatch: ' + str(mismatched[:8]))
        duplicates = set(specs).intersection(header)
        if duplicates:
            raise ValueError('Duplicate tensor across shards: ' + str(sorted(duplicates)[:8]))
        specs.update(header)
    if weight_map is not None and set(weight_map) != set(specs):
        raise ValueError('Checkpoint index/header key mismatch')
    return manifest(specs)


def mean_delta(base, experts):
    import torch
    b = base.to(torch.bfloat16)
    avg = None
    for i, e in enumerate(experts):
        d = e.to(torch.bfloat16) - b
        if avg is None:
            avg = d.clone()
        else:
            avg += (d - avg) / (i + 1)
    if avg is None:
        raise ValueError('No experts')
    return b + avg


def equal_embedding_mean(weights):
    import torch
    weights = list(weights)
    if not weights or any(w.shape != weights[0].shape for w in weights):
        raise ValueError('Expected matching expert embeddings')
    output = torch.empty_like(weights[0], device='cpu', dtype=torch.bfloat16)
    with torch.no_grad():
        for i in range(0, len(output), 512):
            rows = slice(i, i + 512)
            total = weights[0][rows].to(device='cpu', dtype=torch.float32, copy=True)
            for w in weights[1:]:
                total.add_(w[rows].to(device='cpu', dtype=torch.float32))
            output[rows].copy_(total.div_(len(weights)))
    return output


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', required=True)
    parser.add_argument('--baseline', default='mean')
    parser.add_argument('--parameter-scope', default=DEFAULT_SCOPE)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    activate(preset(args.parameter_scope, args.baseline))
    m = checkpoint_manifest(args.base)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('x') as f:
        json.dump(m, f, indent=2)
    print(json.dumps({k: len(m[k]) for k in ['solver_names', 'expert_mean_names', 'average_names', 'base_names']}))
