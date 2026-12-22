"""RegMean for Qwen's interpolated visual position table (no model loading).

For table E [positions, hidden], the position output is A @ E, where each
row of A contains a visual patch's interpolation coefficients. Unlike Linear
weights, E MUST NOT be transposed. Collect G = A.T @ A / valid_patch_count
for each expert, then solve sum(shrink(G_i)) E = sum(shrink(G_i) E_i).

Usage during ordinary, eager calibration forwards (image AND video):
    with PositionGramCollector(model.model.visual) as collector:
        ...  # expert forward passes under torch.no_grad()
    G = collector.gram()
    # After collecting each expert, pass their G and pos_embed.weight tensors
    # to merge_position_embeddings. Caller writes only this returned parameter.

No checkpoint, shared evaluation code or model output is modified by collection.
All statistics/solving use FP32. Singular systems raise rather than silently
adding ridge regularization, averaging, or retaining base rows.
"""
import inspect
import torch


class PositionGramCollector:
    """Hook the installed Qwen3.5 unified interpolation forward, fail closed.

    Visual patches are packed (grid_thw), not text-padded. Text attention masks
    must NOT be applied here. add() also accepts a patch mask for explicit use.
    Memory: positions**2 FP32 values; no [tokens, positions] dense allocation.
    """
    def __init__(self, vision_model, chunk_size=4096):
        if chunk_size <= 0:
            raise ValueError('chunk_size must be positive')
        self.vision = vision_model
        self.positions = vision_model.pos_embed.num_embeddings
        self.chunk_size = chunk_size
        self.sum_gram = torch.zeros(self.positions, self.positions, dtype=torch.float32)
        self.count = 0
        self._handles = []
        self._pending = None

    @torch.no_grad()
    def add(self, indices, weights, valid_mask=None):
        indices = indices.detach().to(device='cpu', dtype=torch.long)
        weights = weights.detach().to(device='cpu', dtype=torch.float32)
        if indices.ndim != 2 or indices.shape != weights.shape:
            raise ValueError('Expected indices and coefficients [patches, taps]')
        if valid_mask is not None:
            mask = valid_mask.detach().to(device='cpu')
            if mask.dtype != torch.bool or mask.shape != indices.shape[:1]:
                raise ValueError('valid_mask must be boolean [patches]')
            indices, weights = indices[mask], weights[mask]
        if not torch.isfinite(weights).all():
            raise ValueError('Non-finite interpolation coefficients')
        if indices.numel() and (indices.min() < 0 or indices.max() >= self.positions):
            raise ValueError('Position index outside embedding table')
        # Include cross-tap products and duplicate-index terms at grid borders.
        for start in range(0, len(indices), self.chunk_size):
            ids = indices[start:start+self.chunk_size]
            coef = weights[start:start+self.chunk_size]
            offsets = ids[:, :, None] * self.positions + ids[:, None, :]
            products = coef[:, :, None] * coef[:, None, :]
            self.sum_gram.view(-1).scatter_add_(0, offsets.reshape(-1), products.reshape(-1))
        self.count += len(indices)

    def gram(self):
        if not self.count:
            raise ValueError('No valid visual patches collected')
        return self.sum_gram / self.count

    def __enter__(self):
        if self._handles:
            raise RuntimeError('Collector already attached')
        forward = inspect.unwrap(type(self.vision).forward)
        source = inspect.getsource(forward)
        if 'self.fast_pos_embed_interpolate(grid_thw)' in source:
            return self._enter_legacy(forward)
        unified = 'self.pos_embed(interp_indices)' in source
        helper_name = ('get_vision_interpolation_indices_and_weights' if unified
                       else 'get_vision_bilinear_indices_and_weights')
        helper = forward.__globals__.get(helper_name)
        if helper is None or (not unified and 'self.pos_embed(bilinear_indices)' not in source):
            raise NotImplementedError('Unsupported vision interpolation forward')
        signature = inspect.signature(forward)

        def before_vision(module, args, kwargs):
            bound = signature.bind(module, *args, **kwargs)
            grid = bound.arguments['grid_thw']
            extra = dict(bound.arguments.get('kwargs', {}))
            options = dict(num_grid_per_side=module.num_grid_per_side,
                           spatial_merge_size=module.config.spatial_merge_size, kwargs=extra)
            if unified:
                options.update(mode=module.interpolation_mode,
                               align_corners=module.interpolation_align_corners)
            indices, weights = helper(grid, **options)
            self._pending = (indices, weights)

        def before_embedding(module, args):
            if self._pending is None:
                raise RuntimeError('pos_embed called outside the captured vision forward')
            indices, weights = self._pending
            if not torch.equal(args[0], indices):
                raise RuntimeError('Observed embedding indices differ from interpolation reconstruction')
            self.add(indices if unified else indices.T, weights if unified else weights.T)
            self._pending = None

        self._handles = [self.vision.register_forward_pre_hook(before_vision, with_kwargs=True),
                         self.vision.pos_embed.register_forward_pre_hook(before_embedding)]
        return self

    def _enter_legacy(self, forward):
        """5.5.x: capture bilinear taps before temporal repeat / patch permutation."""
        legacy = inspect.getsource(inspect.unwrap(type(self.vision).fast_pos_embed_interpolate))
        if 'self.pos_embed(idx_tensor)' not in legacy:
            raise NotImplementedError('Unsupported legacy interpolation implementation')
        signature = inspect.signature(forward)

        def before_vision(module, args, kwargs):
            grid = signature.bind(module, *args, **kwargs).arguments['grid_thw'].tolist()
            ids, weights = [], []
            for t, h, w in grid:
                hs = torch.linspace(0, module.num_grid_per_side - 1, h)
                ws = torch.linspace(0, module.num_grid_per_side - 1, w)
                hf, wf = hs.int(), ws.int()
                hc = (hf + 1).clamp(max=module.num_grid_per_side - 1)
                wc = (wf + 1).clamp(max=module.num_grid_per_side - 1)
                dh, dw = hs - hf, ws - wf
                ids.append(torch.stack([
                    (hh[:, None] * module.num_grid_per_side + ww[None, :]).flatten()
                    for hh, ww in [(hf, wf), (hf, wc), (hc, wf), (hc, wc)]]))
                weights.append(torch.stack([
                    (a[:, None] * b[None, :]).flatten()
                    for a, b in [(1-dh, 1-dw), (1-dh, dw), (dh, 1-dw), (dh, dw)]]))
            # Match actual embedding-dtype rounding before collecting in FP32.
            self._pending = (torch.cat(ids, dim=1).long(),
                             torch.cat(weights, dim=1).to(module.pos_embed.weight.dtype), grid)

        def before_embedding(module, args):
            if self._pending is None:
                raise RuntimeError('Position embedding called outside captured vision forward')
            ids, weights, grid = self._pending
            if not torch.equal(args[0].detach().cpu(), ids):
                raise RuntimeError('Legacy position indices differ from reconstruction')
            offset = 0
            for t, h, w in grid:
                n = h * w
                # Permutation does not change A.T@A; temporal repetition does.
                for _ in range(t):
                    self.add(ids[:, offset:offset+n].T, weights[:, offset:offset+n].T)
                offset += n
            self._pending = None

        self._handles = [self.vision.register_forward_pre_hook(before_vision, with_kwargs=True),
                         self.vision.pos_embed.register_forward_pre_hook(before_embedding)]
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._pending = None


@torch.no_grad()
def merge_position_embeddings(expert_tables, expert_grams, *, non_diagonal_ratio,
                              output_dtype=None, device='cpu'):
    """Return merged [positions, hidden] table; one token-averaged G per expert.

    Ratio is explicit: no unconfirmed experimental default. 0 <= ratio <= 1.
    FP32 Cholesky solve is equivalent to inverse(sum G) @ sum(G E), without
    forming the inverse. For insufficient coverage/singular matrices, stop.
    """
    if not 0 <= non_diagonal_ratio <= 1:
        raise ValueError('non_diagonal_ratio must be in [0, 1]')
    if len(expert_tables) == 0 or len(expert_tables) != len(expert_grams):
        raise ValueError('Need one table and one Gram matrix per expert')
    shape = expert_tables[0].shape
    if len(shape) != 2:
        raise ValueError('Embedding table must be [positions, hidden]')
    output_dtype = output_dtype or expert_tables[0].dtype
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        lhs = torch.zeros(shape[0], shape[0], dtype=torch.float32, device=device)
        rhs = torch.zeros(shape, dtype=torch.float32, device=device)
        for table, gram in zip(expert_tables, expert_grams):
            if table.shape != shape or gram.shape != (shape[0], shape[0]):
                raise ValueError('Mismatched embedding or Gram shapes')
            e = table.detach().to(device=device, dtype=torch.float32)
            g = gram.detach().to(device=device, dtype=torch.float32)
            if not torch.isfinite(e).all() or not torch.isfinite(g).all():
                raise ValueError('Non-finite expert table or Gram matrix')
            if not torch.allclose(g, g.T, atol=1e-6, rtol=1e-5):
                raise ValueError('Gram matrix must be symmetric')
            g = g * non_diagonal_ratio + torch.diag((1-non_diagonal_ratio) * g.diag())
            lhs += g
            rhs += g @ e
        chol, info = torch.linalg.cholesky_ex(lhs)
        if info.item() != 0:
            uncovered = int((lhs.diag() == 0).sum().item())
            raise ValueError(f'Singular/non-positive-definite position system; uncovered rows={uncovered}. No fallback applied.')
        result = torch.cholesky_solve(rhs, chol)
        if not torch.isfinite(result).all():
            raise ValueError('Non-finite merged embedding')
        saved = result.to(dtype=output_dtype)
        if not torch.isfinite(saved).all():
            raise ValueError('Non-finite embedding after output dtype conversion')
    return saved
