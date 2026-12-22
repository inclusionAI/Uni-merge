"""Protect the Triton autotuner's mutable invocation state within an ESM worker."""
from functools import wraps
from threading import RLock

_registry_lock = RLock()


def _serialize(method):
    @wraps(method)
    def call(tuner, *args, **kwargs):
        with _registry_lock:
            lock = getattr(tuner, '_smb_launch_lock', None)
            if lock is None:
                lock = tuner._smb_launch_lock = RLock()
        # FLA's cached tuner calls super().run on the same object.
        with lock:
            return method(tuner, *args, **kwargs)
    call._smb_serialized = True
    return call


def install():
    from triton.runtime.autotuner import Autotuner
    classes = [Autotuner]
    try:
        from fla.ops.utils.cache import CachedAutotuner
    except ImportError:
        pass
    else:
        classes.append(CachedAutotuner)
    for cls in classes:
        for name in ('run', 'warmup'):
            method = vars(cls).get(name)
            if method is not None and not getattr(method, '_smb_serialized', False):
                setattr(cls, name, _serialize(method))
