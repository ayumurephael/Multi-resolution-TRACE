"""Independent interval and pooling checks for MR-TRACE(ZS)."""
import numpy as np
import pytest

from shifted_attention.evaluation._mr_trace_grid import SCALES, _restore, block_view, calibrated_scores, fuse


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


def grids(n, bias=0.):
    return {f"z{d}": np.full((n+d-1)//d, bias, dtype=np.float64) for d in SCALES}


@pytest.mark.parametrize("n", [1, 37, 16383, 16384, 32766, 32767, 65533])
def test_length_threshold_counts_only_eligible_grids(n):
    eligible = sum(len(range(0, n, d)) >= 16384 for d in SCALES)
    unchanged = np.logaddexp(0., 2.)
    adjusted = np.logaddexp(0., -2.)
    expected = (eligible * adjusted + (6 - eligible) * unchanged) / 6.
    np.testing.assert_allclose(calibrated_scores(grids(n, 2.), n), expected, rtol=1e-14)


def half_weight(z):
    evidence = np.logaddexp(0., z)
    return (evidence.sum(0) - (evidence.max(0) + evidence.min(0)) / 2.) / 5.


@pytest.mark.parametrize("n", [739, 16384, 16527])
def test_short_and_mild_calibration(n):
    rng = np.random.default_rng(3)
    raw = grids(n)
    raw["z1"][:] = -3.
    raw["z8"][:] = rng.normal(size=len(raw["z8"])) * 4.
    rows = np.stack([_restore(raw[f"z{d}"], n, d) for d in SCALES])
    if n < 16384:
        sd = rows.std(axis=1)
        rows /= np.maximum(1., sd / max(1e-10, np.median(sd)))[:, None]
    else:
        rise = rows[3] - np.repeat(raw["z8"], 8)[:n]
        rows[3] -= np.median([part.mean() for part in np.array_split(rise, 8)])
    np.testing.assert_allclose(calibrated_scores(raw, n), half_weight(rows), rtol=1e-14)


def test_zero_log_mean_uses_strict_comparison():
    raw = grids(16384)
    for i, u in enumerate(raw.values()):
        u[:] = i
    np.testing.assert_allclose(calibrated_scores(raw, 16384), half_weight(np.arange(6.)), rtol=1e-14)


def test_strong_calibration_on_eligible_rates_only():
    n = 16384
    raw = grids(n)
    raw["z1"][:] = np.tile([0., 2.], n // 2)
    raw["z1"][:3] = [1., 2., 4.]
    expected = (np.logaddexp(0., raw["z1"] - 4.) + 5. * np.log(2.)) / 6.
    np.testing.assert_allclose(calibrated_scores(raw, n), expected, rtol=1e-14)


def test_global_gate_uses_mean_of_exponentials():
    raw = grids(32767)
    raw["z1"][:] = 1.
    raw["z2"][:] = -2.
    # Mean logit < 0 but mean exponentiated logit > 1.
    expected = (np.logaddexp(0., -1.) + np.logaddexp(0., -2.) + 4. * np.log(2.)) / 6.
    np.testing.assert_allclose(calibrated_scores(raw, 32767), expected, rtol=1e-14)


def test_replay_accepts_both_archive_key_conventions_and_needs_signal():
    raw = grids(123)
    x = np.random.default_rng(17).normal(size=123)
    raw["z1"][:] = np.abs(x)
    expected = fuse(raw, x)
    archived = {f"s{d}": raw[f"z{d}"] for d in SCALES}
    np.testing.assert_array_equal(fuse(archived, x[:, None]), expected)
    assert not np.array_equal(expected, calibrated_scores(archived, len(x)))
    with pytest.raises(ValueError, match="observations"):
        fuse(raw, len(x))


def test_extreme_logits_and_invalid_inputs():
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for value in (1000., -1000.):
            assert np.isfinite(calibrated_scores(grids(16384, value), 16384)).all()
    level = grids(32)
    for n in (0, 33):
        with pytest.raises(ValueError):
            calibrated_scores(level, n)
    level["z1"][1] = np.inf
    with pytest.raises(ValueError):
        calibrated_scores(level, 32)
    del level["z1"]
    with pytest.raises(ValueError):
        calibrated_scores(level, 32)
