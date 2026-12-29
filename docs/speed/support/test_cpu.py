"""Check unchanged CPU path, channel ordering and short-input handling without a GPU."""
import numpy as np
import final
import old


def test_cpu():
    rng = np.random.default_rng(19)
    for length, channels in ((1,1), (65,4), (66,1), (67,5), (255,2), (1023,1), (1024,3), (1025,4)):
        x = rng.normal(size=(length, channels)).astype(np.float32)
        if channels > 1:
            x[:, 0] = 4
        if length % 2 == 0:
            x = np.asfortranarray(x)
        raw = [rng.standard_normal((length + d - 1) // d) for d in old.RATES]
        y = old.calibrate(raw)
        np.testing.assert_array_equal(final.calibrate(raw), y)
        expect = old.support_scores(x, y)
        before = x.copy()
        np.testing.assert_array_equal(final.support_scores(x, y), expect)
        np.testing.assert_array_equal(x, before)


if __name__ == '__main__':
    test_cpu()
    print('CPU parity passed')
