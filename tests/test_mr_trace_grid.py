"""Independent interval and pooling checks for MR-TRACE(ZS)."""
import numpy as np
import pytest

from shifted_attention.evaluation._mr_trace_grid import SCALES, _fuse, _restore, block_view, fuse


def test_all_tail_lengths_against_literal_intervals():
    rng = np.random.default_rng(17)
    for n in [*range(1, 99), *range(512, 545), 2048, 2049, 4097]:
        for d in SCALES:
            starts = np.arange(0, n, d)
            centers = (starts + np.minimum(starts + d, n) - 1) / 2
            z = rng.normal(size=len(starts))
            if d == 1:
                np.testing.assert_array_equal(_restore(z, n, d), z)
                continue
            expected = np.full(n, -np.inf)
            for center, value in zip(centers, z):
                left = max(0, int(np.ceil(center - 6 * d)))
                right = min(n, int(np.ceil(center + 6 * d)))
                expected[left:right] = np.maximum(expected[left:right], value)
            np.testing.assert_array_equal(_restore(z, n, d), expected)


def test_short_final_block():
    x = np.arange(18, dtype=np.float32)[:, None]
    pooled, centers = block_view(x, 4)
    np.testing.assert_array_equal(centers, [1.5, 5.5, 9.5, 13.5, 16.5])
    np.testing.assert_array_equal(pooled[:, 0], centers)


@pytest.mark.parametrize("n", [1, 37, 16383, 16384, 32766, 32767, 65533])
def test_length_threshold_counts_only_eligible_grids(n):
    # All six grids participate, but eligibility switches as ceil(n / d)
    # reaches 16384. Any eligible grid has a positive constant background.
    rows = np.full((6, n), 2.)
    eligible = sum(len(range(0, n, d)) >= 16384 for d in SCALES)
    unchanged = np.logaddexp(0., 2.)
    adjusted = np.logaddexp(0., -np.logaddexp(0., 4.))
    expected = (eligible * adjusted + (6 - eligible) * unchanged) / 6.
    np.testing.assert_allclose(_fuse(rows), expected, rtol=1e-14)


def test_low_mean_limits_dispersion_and_downweights_extremes():
    rng = np.random.default_rng(3)
    rows = rng.normal(size=(6, 16527))
    rows[0] = -3.
    rows[4] *= 4.
    sd = rows.std(axis=1)
    norm = rows / np.maximum(1., sd / np.median(sd))[:, None]
    evidence = np.logaddexp(0., norm)
    expected = (evidence.sum(0) - (evidence.max(0) + evidence.min(0)) / 2.) / 5.
    np.testing.assert_allclose(_fuse(rows), expected, rtol=1e-14)


def test_zero_log_mean_uses_strict_comparison():
    rows = np.zeros((6, 16384))
    rows[1:] = np.arange(1., 6.)[:, None]
    evidence = np.logaddexp(0., np.arange(6.))
    expected = np.average(evidence, weights=[1, 2, 2, 2, 2, 1])
    np.testing.assert_allclose(_fuse(rows), expected, rtol=1e-14)


def test_median_of_segment_statistics_and_peak_release():
    # One supported grid. The first segment contains an unusual peak,
    # the seven others contain the same two values in equal proportions.
    n = 16384
    rows = np.zeros((6, n))
    rows[0] = np.tile([0., 2.], n // 2)
    rows[0, :3] = [1., 2., 4.]
    energy = np.log1p((1. + np.exp(4.)) / 2.)
    adjusted = rows[0] - 2. - energy * np.exp(-np.maximum(0., rows[0] - 2.))
    expected = (np.logaddexp(0., adjusted) + 5. * np.log(2.)) / 6.
    np.testing.assert_allclose(_fuse(rows), expected, rtol=1e-14)


def test_global_gate_uses_mean_of_exponentials():
    rows = np.zeros((6, 32767))
    rows[0] = 1.
    rows[1] = -2.
    # Mean logit < 0 but mean exponentiated logit > 1.
    expected = (np.logaddexp(0., -np.logaddexp(0., 2.))
                + np.logaddexp(0., -2. - np.logaddexp(0., -4.)) + 4. * np.log(2.)) / 6.
    np.testing.assert_allclose(_fuse(rows), expected, rtol=1e-14)


def test_extreme_logits_and_invalid_inputs():
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for value in (1000., -1000.):
            assert np.isfinite(_fuse(np.full((6, 16384), value))).all()
    for shape in ((5, 12), (6, 0), (1,), (6, 1, 1)):
        with pytest.raises(ValueError):
            _fuse(np.zeros(shape))
    level = {f"z{d}": np.zeros(32 // d) for d in SCALES}
    for n in (0, 33):
        with pytest.raises(ValueError):
            fuse(level, n)
    level["z1"][1] = np.inf
    with pytest.raises(ValueError):
        fuse(level, 32)
