from __future__ import annotations
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re
import tempfile

from core.checkpoint_audit.util import digest_json as digest, read_json as read, sha256 as sha

ROOT = Path(__file__).resolve().parents[1]
METHODS = {'svc', 'csp', 'poe-ebm', 'ta', 'mean', 'optmerge', 'wudi'}


def event(name, **kw):
    print(json.dumps({'event': name, **kw}, ensure_ascii=False, allow_nan=False), flush=True)


def clean(path):
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError('symlink or aliased path rejected: ' + str(path))
    return path


def write(path, value):
    """Atomic, idempotent same-value JSON; never rewrite conflicting evidence."""
    path = clean(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != value:
            raise FileExistsError('immutable evidence differs: ' + str(path))
        return
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n'
    fd, temp = tempfile.mkstemp(prefix=path.name+'.partial-', dir=path.parent)
    with os.fdopen(fd, 'w') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


@contextmanager
def lock(path):
    path = clean(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another process owns this run/stage: ' + str(path)) from None
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def code_identity():
    repo = Path(__file__).resolve().parents[3]
    result = {name: sha(clean(ROOT/name)) for name in ['UPSTREAM.json', 'METHOD.md']}
    for p in sorted((ROOT/'pmb').glob('*.py')):
        result[str(p.relative_to(ROOT))] = sha(clean(p))
    for p in sorted((repo/'core/checkpoint_audit').glob('*.py')):
        result['core/checkpoint_audit/'+p.name] = sha(clean(p))
    return result


def family(key):
    if key.startswith('mtp.'):
        return 'mtp'
    if key.startswith(('model.visual.', 'model.vision_tower.', 'model.vision_embedder.', 'model.embed_vision.', 'model.multi_modal_projector.')):
        return 'merger' if ('merger' in key or key.startswith(('model.embed_vision.', 'model.multi_modal_projector.'))) else 'vision'
    if key.startswith(('model.audio_tower.', 'model.embed_audio.')):
        return 'audio'
    if key.startswith(('model.language_model.', 'model.layers.', 'model.embed_tokens.', 'model.norm.', 'lm_head.')):
        return 'language'
    return 'other'


def selected(key, spec):
    import sys
    from pathlib import Path
    root=str(Path(__file__).resolve().parents[3])
    if root not in sys.path:sys.path.insert(0,root)
    from core.parameter_scope import selected as shared_selected
    return shared_selected(key,spec)


def runtime(device):
    import torch
    import safetensors
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device != 'cpu':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        if os.environ['CUBLAS_WORKSPACE_CONFIG'] != ':4096:8':
            raise ValueError('fixed CUBLAS_WORKSPACE_CONFIG=:4096:8 required')
        if not re.fullmatch(r'cuda:\d+', device) or not torch.cuda.is_available():
            raise ValueError('unavailable/invalid CUDA device: ' + device)
        torch.cuda.set_device(int(device.split(':')[1]))
        # Lazy init first: vendor runtime cannot reset stats before init.
        torch.empty(1, device=device)
        free, _ = torch.cuda.mem_get_info(int(device.split(':')[1]))
        if free < 16 * 1024**3:
            raise ValueError('need at least 16 GiB free for matrix smoke: ' + device)
    return {'torch': torch.__version__, 'safetensors': safetensors.__version__,
            'deterministic': True, 'tf32': False, 'compute_dtype': 'float32',
            'device_type': 'cpu' if device == 'cpu' else torch.cuda.get_device_name(int(device.split(':')[1]))}


def model_path(root):
    root = clean(root)
    cfg = read(root/'config.used.json')
    name = cfg.get('export_name')
    if name is None: return root/'merged-model'  # legacy local fixture only
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or name in {'state', 'logs'}:
        raise ValueError('unsafe export_name')
    return clean(root.parent/name)
