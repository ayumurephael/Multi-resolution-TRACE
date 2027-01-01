"""Reference tests for the released 8-point / 32-point exclusion readout."""
import numpy as np
import pytest
import torch

from shifted_attention.evaluation._mr_trace_support import (
    _reference_ids, _restore, calibrate, support_scores,
)

RATES = (1, 2, 4, 8, 16, 32)


def _naive_restore(x, d, n):
    if d == 1:
        return x.copy()
    z = np.full(n, -np.inf)
    for j, value in enumerate(x):
        center = (j*d + min((j+1)*d, n) - 1)/2
        lo = max(0, int(np.ceil(center - 6*d)))
        hi = min(n, int(np.ceil(center + 6*d)))
        z[lo:hi] = np.maximum(z[lo:hi], value)
    return z


def test_half_open_intervals_and_final_bin_center():
    rng = np.random.default_rng(112)
    for d in RATES:
        for n in [1, 9*d, 13*d+1, 17*d-1]:
            x = rng.normal(size=(n+d-1)//d)
            x[-1] = 100.
            np.testing.assert_array_equal(_restore(x, d, n), _naive_restore(x, d, n))


def _half_weight(z):
    a = np.sort(np.logaddexp(0., z), axis=0)
    return np.average(a, axis=0, weights=[.5, 1, 1, 1, 1, .5])


def test_short_calibration_compresses_wide_rows():
    rng = np.random.default_rng(11)
    n = 509
    raw = [rng.normal(size=(n+d-1)//d)*d for d in RATES]
    z = np.stack([_naive_restore(v, d, n) for v, d in zip(raw, RATES)])
    sd = z.std(axis=1)
    z /= np.maximum(1., sd / np.median(sd))[:, None]
    np.testing.assert_allclose(calibrate(raw), _half_weight(z), atol=1e-12)


def test_gate_equal_one_subtracts_lift_on_every_coarse_rate():
    # Only 1x qualifies, with exp(U) exactly one. This must select mild.
    n = 16384
    raw = [np.zeros(n)] + [np.arange(n//d, dtype=float) % 3 for d in RATES[1:]]
    z = np.stack([_naive_restore(v, d, n) for v, d in zip(raw, RATES)])
    for row, v, d in zip(z, raw, RATES):
        gain = row - np.repeat(v, d)
        row -= np.median(gain.reshape(8, -1).mean(axis=1))
    np.testing.assert_allclose(calibrate(raw), _half_weight(z), atol=1e-12)


@pytest.mark.parametrize("n", [32766, 32767])
def test_strong_gate_only_debits_eligible_rows(n):
    raw = [np.full((n+d-1)//d, float(d)) for d in RATES]
    signed = [-d if len(v) >= 16384 else d for d, v in zip(RATES, raw)]
    np.testing.assert_allclose(calibrate(raw), np.logaddexp(0., signed).mean(), atol=1e-12)


def test_skip_incomplete_key_and_cap_at_768():
    for n in [66, 67, 1535, 1536, 1537, 4221, 99173]:
        ids = _reference_ids(n)
        expected = np.linspace(0, n//2-1, min(768, n//2), dtype=np.float32).round()
        np.testing.assert_array_equal(ids, expected)
        assert ids[-1] * 2 + 1 < n
        assert np.all(np.diff(ids) > 0)


def _center(x):
    x = x - x.mean()
    return x / np.sqrt(np.mean(x*x) + 1.e-8)


def _reference(x, native):
    """Literal short-input computation. No tiled distances or folded normalizations."""
    n, channels = x.shape
    if n < 66:
        return native.copy()
    y = _center(native)
    total = np.zeros_like(y)
    for signal in x.T.astype(float):
        normalized = (signal - signal.mean()) / np.sqrt(signal.var()) if np.ptp(signal) else np.zeros_like(signal)
        for d in RATES:
            m = (n+d-1)//d
            if m < 66:
                continue
            pooled = np.array([normalized[t:t+d].mean() for t in range(0, n, d)])
            padded = np.pad(pooled, (3, 3+m%2))
            windows = np.stack([padded[j:j+8] for j in range(0, m, 2)])
            locations = np.arange(0, m-1, 2)
            assert len(locations) <= 768
            pairs = []
            for j, window in enumerate(windows):
                allowed = np.abs(2*j-locations) >= 32
                keys = windows[:len(locations)][allowed]
                distance = np.square(keys - window).sum(axis=1)
                weight = np.exp(-(distance-distance.min())/.08)
                pairs.append(np.sqrt(np.average(distance, weights=weight)/8 + 1.e-8) - 1.e-4)
            v = np.repeat(pairs, 2)[:m]
            v /= np.sqrt(np.mean(v*v) + 1.e-8)
            h = _center(np.interp((np.arange(n)+.5)/d-.5, np.arange(m), v))
            total += h * max(0., np.mean(y*h))
    return y + total/channels


@pytest.mark.parametrize("n", [65, 66, 67, 130, 131, 265])
def test_dense_reference_with_odd_tail_and_constant_channel(n):
    rng = np.random.default_rng(n)
    x = rng.normal(size=(n, 3)).astype(np.float32)
    x[:, 2] = 3.
    native = np.square(x[:, 0].astype(float)) + rng.random(n)
    for values in [x, x[:, :1]]:
        expected = _reference(values, native)
        out = support_scores(values, native)
        assert out.shape == (n,) and out.dtype == np.float64
        np.testing.assert_allclose(out, expected, atol=5.e-6, rtol=2.e-5)
        if values.shape[1] == 1:
            np.testing.assert_array_equal(out, support_scores(values[:, 0], native))
    np.testing.assert_allclose(support_scores(x, np.zeros(n)), 0., atol=1.e-12)


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        calibrate([np.ones(3) for _ in RATES])
    with pytest.raises(ValueError):
        support_scores([1., np.nan], [1., 2.])
    with pytest.raises(ValueError):
        support_scores(np.ones((4, 2)), np.ones((4, 1)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_matches_cpu_for_chunk_tail_and_sampled_keys():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(8201, 1)).astype(np.float32)
    base = np.square(x[:, 0])
    expected = support_scores(x, base)
    actual = support_scores(x, base, device="cuda")
    np.testing.assert_allclose(actual, expected, atol=2.e-5, rtol=4.e-5)
