"""Local, strict, atomic metadata; locks never remove another run's outputs."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

from core.checkpoint_audit.util import digest_json as digest, read_json as read, sha256 as sha


def event(kind, **fields):
    print(json.dumps({'event': kind, **fields}, ensure_ascii=False, allow_nan=False), flush=True)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError('refusing symlink output: ' + str(path))
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name,
                                     suffix='.tmp', delete=False, encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        temporary = stream.name
    os.replace(temporary, path)


@contextmanager
def lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / '.empp.lock'
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another process owns this stage: ' + str(directory)) from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def save_tensors(path, tensors):
    from safetensors.torch import save_file
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, suffix='.tmp', dir=path.parent)
    os.close(fd)
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in tensors.items()}, temporary)
    os.replace(temporary, path)
    return sha(path)


def checked_tensors(path, checksum):
    from safetensors.torch import load_file
    path = Path(path)
    if path.is_symlink() or sha(path) != checksum:
        raise ValueError('tensor artifact hash mismatch: ' + str(path))
    return load_file(str(path), device='cpu')


def assert_finite(value, label):
    import torch
    if not torch.isfinite(value).all():
        raise ValueError('nonfinite tensor: ' + label)


def family(key):
    if key.startswith('model.visual.'):
        return 'merger' if '.merger.' in key or '.deepstack_merger_list.' in key else 'vision'
    return 'language'


def code_identity():
    root = Path(__file__).resolve().parents[1]
    repo = Path(__file__).resolve().parents[3]
    files = {str(p.relative_to(root)): sha(p) for p in sorted((root / 'empp').glob('*.py'))}
    for p in sorted((repo / 'core/checkpoint_audit').glob('*.py')):
        files['core/checkpoint_audit/' + p.name] = sha(p)
    shared_attention = root.parent / 'smb' / 'smb' / 'adapter.py'
    files['backends/smb/smb/adapter.py'] = sha(shared_attention)
    return digest(files)
