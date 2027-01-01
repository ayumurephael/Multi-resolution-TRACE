"""Inference-only six-rate calibration and local evidence for TRACE."""
import numpy as np

RATES = (1, 2, 4, 8, 16, 32)
_BUDGET = 768
_MIN_POINTS = 66
_CHUNK = 1024


def _restore(x, d, n):
    if d == 1:
        return x
    bins = np.lib.stride_tricks.sliding_window_view(np.pad(x, 6, constant_values=-np.inf), 12)
    aligned = np.repeat(bins.max(axis=1), d)[d // 2:d // 2 + n]
    # Center the final, potentially incomplete bin on its actual samples.
    if n % d:
        start = max(0, n - (n % d + 1) // 2 - 6*d)
        np.maximum(aligned[start:], x[-1], out=aligned[start:])
    return aligned


def calibrate(raw):
    """Fuse the six window-averaged, pre-restoration logit vectors."""
    raw = tuple(np.asarray(a, dtype=np.float64) for a in raw)
    if len(raw) != 6 or raw[0].ndim != 1 or not len(raw[0]):
        raise ValueError("Expected six nonempty, one-dimensional logit vectors")
    n = len(raw[0])
    if any(x.shape != ((n+d-1)//d,) or not np.isfinite(x).all() for d, x in zip(RATES, raw)):
        raise ValueError("Invalid logit vector length or nonfinite logit")
    aligned = np.stack([_restore(x, d, n) for x, d in zip(raw, RATES)])
    eligible = [j for j, x in enumerate(raw) if len(x) >= 8*2048]
    strong = False
    if not eligible:
        std = aligned.std(axis=1)
        aligned /= np.maximum(1., std / max(float(np.median(std)), 1.e-10))[:, None]
    else:
        peaks = np.zeros(len(RATES))
        levels = []
        for j in eligible:
            chunks = np.array_split(aligned[j], 8)
            maxima = [a.max() for a in chunks]
            peaks[j] = np.median(maxima)
            averages = []
            for block, high in zip(chunks, maxima):
                offset = high if abs(high) >= 300. else 0.
                averages.append(offset + np.log(np.exp(block-offset).mean()))
            levels.append(np.median(averages))
        strong = max(levels) > 700 or np.exp(levels).mean() > 1.
        if strong:
            aligned -= 2. * np.maximum(peaks, 0.)[:, None]
        else:
            for d, x, z in zip(RATES, raw, aligned):
                if d > 1:
                    rise = z - np.repeat(x, d)[:n]
                    z -= np.median([a.mean() for a in np.array_split(rise, 8)])
    pos = (np.log1p(np.exp(aligned)) if aligned.max() < 700. else np.logaddexp(0., aligned))
    if strong:
        return pos.mean(axis=0)
    pos.sort(axis=0)
    return (pos[1:5].sum(axis=0) + .5*(pos[0]+pos[-1])) / 5.


def _reference_ids(length):
    # Only complete central pairs can be keys, including for odd lengths.
    count = length // 2
    grid = np.linspace(0, count-1, min(_BUDGET, count), dtype=np.float32)
    return np.rint(grid).astype(np.int64)


def _cpu_evidence(patches, idx):
    from scipy.spatial.distance import cdist
    keys = patches[idx].astype(np.float64)
    energy = np.empty(len(patches), np.float32)
    for start in range(0, len(patches), _CHUNK):
        chunk = patches[start:start+_CHUNK]
        cost = cdist(chunk, keys, metric="sqeuclidean").astype(np.float32)
        # The index unit is a pair of pooled points. Distance exactly 32 is legal.
        ids = np.arange(start, start+len(chunk))
        cost[np.abs(ids[:, None] - idx[None, :]) < 16] = np.inf
        minimum = cost.min(axis=1, keepdims=True)
        cost -= minimum
        cost *= 12.5
        np.minimum(cost, 80., out=cost)
        weights = np.exp(-cost)
        average = np.sum(cost*weights, axis=1) / weights.sum(axis=1)
        energy[start:start+len(chunk)] = (minimum[:, 0] + .08*average) * .125
    return np.sqrt(energy + 1.e-8) - 1.e-4


try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None


if triton is not None:
    @triton.jit
    def _support_distances(X, K, Dst, M, N, offset, width,
                           BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr):
        """Direct FP32 squared Euclidean distances over channel-local eight-point patches."""
        i = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
        j = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        ids = tl.load(K + j, mask=j < N, other=0).to(tl.int32)
        local = (i + offset) % width
        base = i + offset - local
        terms = ()
        for k in tl.static_range(8):
            q = tl.load(X + (i + offset) * 8 + k, mask=i < M, other=0.)
            key = tl.load(X + (base[:, None] + ids[None, :]) * 8 + k,
                          mask=(i < M)[:, None], other=0.)
            dx = q[:, None] - key
            terms += (dx * dx,)
        # Match direct CUDA cdist p=2. D=8 reduces at offsets 4, 2, 1.
        # Preserve the rounded square root followed by the square, with FMA off.
        left = (terms[0] + terms[4]) + (terms[2] + terms[6])
        right = (terms[1] + terms[5]) + (terms[3] + terms[7])
        d = tl.sqrt_rn(left + right)
        z = tl.where(tl.abs(local[:, None] - ids[None, :]) < 16, float('inf'), d * d)
        tl.store(Dst + i[:, None] * N + j[None, :], z, mask=(i < M)[:, None] & (j < N)[None, :])


def _grouped_evidence(arrays, indices, device):
    """Transfer all six rates together. Neighbors never cross channels or rates."""
    import torch
    with torch.cuda.device(device), torch.inference_mode(), torch.autocast("cuda", enabled=False):
        packed = np.concatenate([v.reshape(-1, 8) for v in arrays], axis=0)
        values = torch.from_numpy(packed).to(device)
        refs = torch.from_numpy(np.concatenate(indices)).to(device)
        energies = []
        qpos = kpos = 0
        for array, idx in zip(arrays, indices):
            batch, rows, _ = array.shape
            keys = refs[kpos:kpos + len(idx)]
            source = values[qpos:qpos + batch * rows]
            qpos += batch * rows
            kpos += len(idx)
            # A non-vector-aligned key count changes PyTorch reduction rounding
            # if rows from multiple channels share a batch. Keep those separate.
            step = 4 * _CHUNK if len(idx) % 4 == 0 else rows
            for start in range(0, batch * rows, step):
                m = min(batch * rows - start, step)
                cost = torch.empty((m, len(idx)), dtype=torch.float32, device=device)
                grid = (triton.cdiv(m, 16), triton.cdiv(len(idx), 64))
                _support_distances[grid](source, keys, cost, m, len(idx), start, rows,
                                         16, 64, num_warps=4, enable_fp_fusion=False)
                minimum = cost.amin(-1, keepdim=True)
                cost.sub_(minimum).mul_(12.5).clamp_max_(80.)
                weights = torch.exp(-cost)
                avg = (weights * cost).sum(-1) / weights.sum(-1)
                energies.append((minimum[:, 0] + .08 * avg) * .125)
        scores = ((torch.cat(energies) + 1.e-8).sqrt() - 1.e-4).cpu().numpy()
        result = []
        qpos = 0
        for array in arrays:
            batch, rows, _ = array.shape
            result.append(scores[qpos:qpos + batch * rows].reshape(batch, rows))
            qpos += batch * rows
        return result


def _support_unit(row):
    """Dimensionless residual for a nonconstant support signal, in either path."""
    z = row.astype(np.float64)
    z -= z.mean()
    z /= np.abs(z).max()
    return (z / np.sqrt(np.mean(z*z))).astype(np.float32)


def _grouped_add(total, y, rows, keys, device):
    """Pool on CPU to retain NumPy rounding and fuse channels in reference order."""
    n = len(y)
    active = []
    for row in rows:
        if row.min() != row.max():
            active.append(_support_unit(row))
    if not active:
        return
    arrays = []
    nonzero = []
    for d in keys:
        batch = []
        mask = []
        idx = np.arange(0, n, d)
        for z in active:
            if d == 1:
                u = z
            else:
                u = np.add.reduceat(z, idx)
                u[:-1] /= d
                u[-1] /= (n-1) % d + 1
            mask.append(np.any(u))
            padded = np.pad(u, (3, 3+len(u)%2))
            batch.append(np.lib.stride_tricks.sliding_window_view(padded, 8)[::2])
        arrays.append(np.ascontiguousarray(np.stack(batch)))
        nonzero.append(mask)
    energy = _grouped_evidence(arrays, list(keys.values()), device)
    for j in range(len(active)):
        for k, d in enumerate(keys):
            if nonzero[k][j]:
                _add(total, y, energy[k][j], (n+d-1)//d, d)


def _cuda_evidence(patches, idx, device):
    import torch
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        values = torch.from_numpy(patches).to(device)
        refs = torch.from_numpy(idx).to(device)
        keys = values[refs]
        local = []
        for start in range(0, len(patches), 4*_CHUNK):
            chunk = values[start:start+4*_CHUNK]
            ids = torch.arange(start, start+len(chunk), device=device)
            # Direct distances avoid cancellation in ||q||^2 + ||k||^2 - 2 q.k.
            cost = torch.cdist(chunk, keys, compute_mode="donot_use_mm_for_euclid_dist").square_()
            cost.masked_fill_((ids[:, None]-refs).abs() < 16, torch.inf)
            minimum = cost.amin(-1, keepdim=True)
            cost.sub_(minimum).mul_(12.5).clamp_max_(80.)
            weights = torch.exp(-cost)
            avg = (weights*cost).sum(-1) / weights.sum(-1)
            local.append((minimum[:, 0] + .08*avg) * .125)
        e = torch.cat(local)
        return ((e + 1.e-8).sqrt() - 1.e-4).cpu().numpy()


def _add(total, y, paired, length, d):
    # Fold both RMS normalizations into a single coefficient.
    n = len(y)
    pooled = np.repeat(paired, 2)[:length]
    pre = np.mean(np.square(pooled, dtype=np.float64)) + 1.e-8
    z = pooled
    if d > 1:
        # align_corners=False, scale_factor=d, then truncate to n.
        z = np.empty(length*d, np.float32)
        shift = d // 2
        z[:shift], z[-shift:] = pooled[0], pooled[-1]
        middle = z[shift:-shift].reshape(length-1, d)
        middle[:] = (np.diff(pooled)/d)[:, None] * (np.arange(d, dtype=np.float32)+.5)
        middle += pooled[:-1, None]
        z = z[:n]
    mu = z.mean(dtype=np.float64)
    var = max(0., np.mean(np.square(z, dtype=np.float64)) - mu*mu) + 1.e-8*pre
    xy = np.mean(np.multiply(z, y, dtype=np.float64))
    total += np.float32(max(0., xy) / var) * (z-np.float32(mu))


def support_scores(x, native, *, device="cpu"):
    """Apply the frozen readout to finite raw [T,C] values and calibrated [T] scores."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    native = np.asarray(native, dtype=np.float64)
    if x.ndim != 2 or not x.size or native.shape != (len(x),):
        raise ValueError("Expected nonempty values [T,C] and scores [T]")
    if not np.isfinite(native).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite support inputs")
    n, channels = x.shape
    if n < _MIN_POINTS:
        return native.copy()
    y = native.astype(np.float32)
    y -= y.mean(dtype=np.float64)
    y /= np.sqrt((y*y).mean(dtype=np.float64) + 1.e-8)
    total = np.zeros_like(y)
    cuda = str(device).split(":")[0] == "cuda"
    keys = {d: _reference_ids((n+d-1)//d) for d in RATES if (n+d-1)//d >= _MIN_POINTS}
    if cuda and triton is not None and hasattr(tl, 'sqrt_rn') and n <= 2**20:
        import torch
        if torch.cuda.get_device_capability(device)[0] == 9:
            # Cap staging storage at roughly one million samples per batch.
            chunk_size = max(1, min(64, 2**20 // n))
            for start in range(0, channels, chunk_size):
                _grouped_add(total, y, x.T[start:start+chunk_size], keys, device)
            return (y + total / channels).astype(np.float64)
    for row in x.T:
        if row.min() == row.max():
            continue
        z = _support_unit(row)
        for d, idx in keys.items():
            if d == 1:
                u = z
            else:
                u = np.add.reduceat(z, np.arange(0, n, d))
                u[:-1] /= d
                u[-1] /= (n-1) % d + 1
            if not np.any(u):
                continue
            padded = np.pad(u, (3, 3+len(u)%2))
            patches = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(padded, 8)[::2])
            paired = _cuda_evidence(patches, idx, device) if cuda else _cpu_evidence(patches, idx)
            _add(total, y, paired, len(u), d)
    return (y + total / channels).astype(np.float64)
