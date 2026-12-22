"""Serialize host launches of Qwen's FLA chunk kernels across replica threads."""
from functools import wraps
from threading import Lock

_chunk_lock = Lock()


def protect_replicas(model):
    modules = getattr(model, "modules", None)
    if not callable(modules):
        return model
    for layer in modules():
        kernel = getattr(layer, 'chunk_gated_delta_rule', None)
        if not callable(kernel) or not getattr(kernel, '__module__', '').startswith('fla.'):
            continue
        if getattr(kernel, '_smb_thread_guard', False):
            continue
        layer.chunk_gated_delta_rule = guarded(kernel)
    return model


def guarded(kernel):
    @wraps(kernel)
    def launch(*args, **kwargs):
        with _chunk_lock:
            return kernel(*args, **kwargs)
    launch._smb_thread_guard = True
    return launch
