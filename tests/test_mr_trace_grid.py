"""MR-TRACE grid tests using literal support intervals as the oracle."""

import unittest

import numpy as np

from shifted_attention.evaluation._mr_trace_grid import SCALES, block_view, fuse


def _oracle(path, n, width, diff):
    result = np.zeros(n)
    for d in SCALES:
        start = np.arange(0, n, d)
        centers = (start + np.minimum(start + d, n) - 1) / 2
        if diff:
            centers = (centers[:-1] + centers[1:]) / 2
        activated = np.logaddexp(0., path[f"z{d}"])
        if d == 1 and not diff:
            result += activated
            continue
        covered = np.full(n, -np.inf)
        for c, score in zip(centers, activated):
            # Half-open intervals, evaluated at integer timestamps.
            left = max(0, int(np.ceil(c - width * d / 2)))
            right = min(n, int(np.ceil(c + width * d / 2)))
            np.maximum(covered[left:right], score, out=covered[left:right])
        result += covered
    return result / len(SCALES)


def _random_path(rng, n, diff):
    return {f"z{d}": rng.normal(size=(n + d - 1) // d - int(diff)) for d in SCALES}


class GridTest(unittest.TestCase):
    def test_all_tail_lengths_and_both_paths(self):
        rng = np.random.default_rng(17)
        for n in [*range(1, 99), *range(512, 545), 2048, 2049, 4097]:
            level = _random_path(rng, n, False)
            diff = _random_path(rng, n, True)
            for width in (4, 12):
                expected = _oracle(level, n, width, False)
                np.testing.assert_array_equal(fuse(level, None, n, width), expected)
                if n > 32:
                    expected += _oracle(diff, n, width, True)
                    np.testing.assert_array_equal(fuse(level, diff, n, width), expected)

    def test_short_final_block(self):
        x = np.arange(18, dtype=np.float32)[:, None]
        pooled, centers = block_view(x, 4)
        np.testing.assert_array_equal(centers, [1.5, 5.5, 9.5, 13.5, 16.5])
        np.testing.assert_array_equal(pooled[:, 0], centers)
        np.testing.assert_array_equal(np.diff(pooled, axis=0)[:, 0], [4., 4., 4., 3.])

    def test_native_logits_are_not_spread(self):
        n = 128
        level = {f"z{d}": np.full(n // d, -1000.) for d in SCALES}
        level["z1"][5] = 6000.
        expected = np.zeros(n)
        expected[5] = 1000.
        np.testing.assert_array_equal(fuse(level, None, n), expected)

    def test_invalid_input(self):
        level = _random_path(np.random.default_rng(13), 32, False)
        with self.assertRaises(ValueError):
            fuse(level, None, 32, width=8)
        with self.assertRaises(ValueError):
            fuse(level, {}, 32)
        with self.assertRaises(ValueError):
            fuse(level, None, 33)
        level["z1"][1] = np.inf
        with self.assertRaises(ValueError):
            fuse(level, None, 32)


if __name__ == "__main__":
    unittest.main()
