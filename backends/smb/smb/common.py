"""Immutable evidence, bounded paths and numerical checks for sample baselines."""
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
ONLINE_ROOT = Path(__file__).resolve().parents[3]
METHODS = ('esm', 'regmean-plusplus', 'modulefit', 'cads-flow', 'cads-flow-irls', 'calibflow')


def event(event_name, **fields):
    print(json.dumps({'event': event_name, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def clean(path):
    path = Path(path).absolute()
    if path.resolve() != path:
        raise ValueError('aliased or symlink path rejected: ' + str(path))
    return path


def finite(value, label):
    import torch
    if not bool(torch.isfinite(value).all()):
        raise ValueError('nonfinite ' + label)
    return value


def publish_temp(temp, path):
    """Never replace existing evidence; equality permits crash recovery."""
    temp, path = clean(temp), clean(path)
    try:
        os.link(temp, path)
    except FileExistsError:
        if sha(temp) != sha(path):
            raise FileExistsError('immutable evidence differs: ' + str(path)) from None
    finally:
        temp.unlink()  # Only the new temporary file created by this call.


def write(path, value):
    path = clean(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)+'\n'
    fd, temp = tempfile.mkstemp(prefix=path.name+'.partial-', dir=path.parent)
    with os.fdopen(fd, 'w') as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    publish_temp(temp, path)


def save(path, tensors):
    from safetensors.torch import save_file
    path = clean(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name+'.partial-', dir=path.parent); os.close(fd)
    values = {k: finite(v.detach(), k).cpu().contiguous().clone() for k,v in tensors.items()}
    save_file(values, temp, metadata={'format':'pt'})
    with open(temp, 'rb') as stream: os.fsync(stream.fileno())
    publish_temp(temp, path)
    return sha(path)


def tensors(path, checksum):
    from safetensors.torch import load_file
    path = clean(path)
    if sha(path) != checksum: raise ValueError('tensor checksum mismatch: ' + str(path))
    values = load_file(path)
    for key,value in values.items(): finite(value, key)
    return values


@contextmanager
def lock(path):
    path = clean(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try: fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('another process owns run/stage') from None
        try: yield
        finally: fcntl.flock(stream, fcntl.LOCK_UN)


def identity():
    paths = [ROOT/'METHOD.md', ROOT/'UPSTREAM.json']
    paths += [p for directory in ('smb','reference') for p in sorted((ROOT/directory).glob('*')) if p.is_file()]
    result = {str(p.relative_to(ROOT)):sha(p) for p in paths}
    paths = sorted((ONLINE_ROOT/'core/checkpoint_audit').glob('*.py'))
    paths += sorted((ROOT/'regmean').glob('*.py'))
    paths += [ONLINE_ROOT/'core/parameter_scope.py', ONLINE_ROOT/'core/calibration_inputs.py']
    for p in paths:
        result[str(p.relative_to(ONLINE_ROOT))] = sha(p)
    return result


def family(key):
    if key.startswith('mtp.'): return 'mtp'
    if key.startswith(('model.visual.', 'model.vision_tower.', 'model.vision_embedder.', 'model.embed_vision.', 'model.multi_modal_projector.')):
        return 'merger' if ('.merger.' in key or key.startswith(('model.embed_vision.', 'model.multi_modal_projector.'))) else 'vision'
    if key.startswith(('model.audio_tower.', 'model.embed_audio.')): return 'audio'
    if key.startswith(('model.language_model.', 'model.layers.', 'model.embed_tokens.', 'model.norm.', 'lm_head.')): return 'language'
    raise ValueError('unknown parameter family: ' + key)


def selected(key, spec):
    import sys
    from pathlib import Path
    root=str(Path(__file__).resolve().parents[3])
    if root not in sys.path:sys.path.insert(0,root)
    from core.parameter_scope import selected as shared_selected
    return shared_selected(key,spec)


def model_path(root):
    root = clean(root)
    cfg = read(root/'config.used.json')
    name = cfg.get('export_name')
    if name is None: return root/'merged-model'  # legacy local fixture only
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name) or name in {'state', 'logs'}:
        raise ValueError('unsafe export_name')
    return clean(root.parent/name)
