"""Activation recomputation for long Qwen student sequences."""
from functools import wraps

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from torch.utils.checkpoint import checkpoint


def checkpoint_long_decoder(forward, min_tokens=4096):
    """Keep only block inputs across the forward pass; offload one replay at a time."""
    @wraps(forward)
    def wrapped(hidden_states, *args, **kwargs):
        if not torch.is_grad_enabled() or hidden_states.shape[-2] < min_tokens:
            return forward(hidden_states, *args, **kwargs)
        flat, layout = tree_flatten(((hidden_states, *args), kwargs))

        def replay(_anchor, *values):
            call_args, call_kwargs = tree_unflatten(values, layout)
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                return forward(*call_args, **call_kwargs)

        # The first block can have frozen inputs and still contain learnable coefficients.
        anchor = hidden_states.new_empty(0, requires_grad=True)
        return checkpoint(replay, anchor, *flat, use_reentrant=True)

    return wrapped
