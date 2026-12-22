"""Row-blocked objectives for the test parameter scope."""
import torch


BLOCK_ROWS = 1024


@torch.no_grad()
def prepare(matrix, method, rank_divisor):
    # One expert at a time. Only the reduced SVD needs a full FP32 input.
    rows, cols = matrix.shape
    if method == 'optmerge':
        value = matrix.float()
        norm = torch.linalg.vector_norm(value).square()
        rank = min(rows, cols) // rank_divisor
        if rank == 0 or not bool(norm):
            return None
        u, s, vh = torch.linalg.svd(value, full_matrices=False)
        u = u[:, :rank]
        s = s[:rank]
        vh = vh[:rank]
        factor = (s[:, None] * vh).to(matrix.dtype)
        target = torch.empty_like(matrix)
        for start in range(0, rows, BLOCK_ROWS):
            block = slice(start, start + BLOCK_ROWS)
            target[block] = (u[block] * s) @ vh
        return target, factor, norm, False

    # For wide layers a compact direct projection costs less than a cols² Gram.
    gram = None
    if cols <= rows:
        gram = torch.zeros(cols, cols, dtype=torch.float32, device=matrix.device)
    norm = torch.zeros((), dtype=torch.float32, device=matrix.device)
    for block in matrix.split(BLOCK_ROWS):
        value = block.float()
        norm += value.square().sum()
        if gram is not None:
            gram.addmm_(value.T, value)
    norm = norm.to(matrix.dtype).float()
    if not bool(norm):
        return None
    return matrix, matrix if gram is None else gram, norm, gram is not None


@torch.no_grad()
def loss_and_grad(merged, terms, block_rows=BLOCK_ROWS):
    loss = merged.new_zeros((), dtype=torch.float32)
    grad = torch.empty_like(merged)
    for start in range(0, len(merged), block_rows):
        block = slice(start, start + block_rows)
        current = merged[block].float()
        gradient = torch.zeros_like(current)
        for target, factor, norm, is_gram in terms:
            error = current - target[block].float()
            if is_gram:
                projected = error @ factor
                loss += (projected * error).sum() / norm
                gradient += projected * (2 / norm)
            else:
                right = factor.float()
                projected = error @ right.T
                loss += projected.square().sum() / norm
                gradient += (projected @ right) * (2 / norm)
        grad[block] = gradient
    return loss, grad


@torch.no_grad()
def solve(vectors, method, steps, lr, device, momentum=0.0, rank_divisor=None):
    dtype = vectors[0].dtype if method == 'wudi' else torch.bfloat16
    total = torch.zeros_like(vectors[0], dtype=torch.float32, device=device)
    terms = []
    for vector in vectors:
        matrix = vector.detach().to(device=device, dtype=dtype)
        total.add_(matrix)
        term = prepare(matrix, method, rank_divisor or len(vectors))
        if term is not None:
            terms.append(term)
    merged = torch.nn.Parameter(total.div_(len(vectors)).to(dtype))
    del total
    if not terms:
        return merged.detach().cpu()
    if method == 'wudi':
        optimizer = torch.optim.Adam([merged], lr=lr)
    else:
        optimizer = torch.optim.SGD([merged], lr=lr, momentum=momentum)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss, merged.grad = loss_and_grad(merged, terms)
        if not torch.isfinite(loss) or not torch.isfinite(merged.grad).all():
            raise FloatingPointError(f'{method} non-finite loss or gradient at step {step}')
        optimizer.step()
    if not torch.isfinite(merged).all():
        raise FloatingPointError(f'{method} non-finite result')
    return merged.detach().cpu()
