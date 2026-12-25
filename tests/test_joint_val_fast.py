"""Shape-only regression for heterogeneous validation. No timing or GPU required."""
from collections import Counter
from math import ceil

import numpy as np
import pytest

from shifted_attention import joint_validation as jv
from shifted_attention.evaluation.occupancy import _plan
from shifted_attention.joint_data.protocol import LENGTHS, WIDTHS
from shifted_attention.raw_views import RATES, WINDOW


BUDGETS = (20, 12, 2, 20, 1, 2)


def _calls(stage, t, n, count, b):
    """Count calls independently from the cost function and check both peak limits."""
    grid_cap = 32768 if b <= 1 else 131072
    if stage == "root":
        if n == 1:
            return 0
        batch = jv._root_batch(t,n,b)
        assert batch*t*n <= grid_cap or (b >= 6 and batch == 1)
        return ceil(count/batch)
    outer = jv._parent_batch(t,n,b)
    assert outer*t*n <= (8388608 if b >= 6 else grid_cap*32)
    fixed = jv._parent_window_batch(t,n,b)
    calls = 0
    for d in RATES:
        grid = min(WINDOW,ceil(t/d))
        chunk = fixed or max(1,min(32,131072//(grid*n),4194304//(grid*n*d)))
        assert chunk*grid*n <= grid_cap or (b >= 6 and chunk == 1)
        for group in _plan(t,d)[0]:
            for start in range(0,count,outer):
                calls += ceil(len(group)*min(count-start,outer)/chunk)
    return calls


@pytest.mark.parametrize("stage", ["root", "point"])
def test_balance_cost_and_exact_indices(stage):
    # Full parent shape histogram; for roots use a four-length, equal-width
    # stress case where all multivariate rows are rankable.
    sizes, repeat = (LENGTHS,40) if stage == "point" else ((256,512,1024,2048),6000)
    shapes = [(t,n) for t in sizes for n in WIDTHS]*repeat
    ts,ns = np.asarray(shapes,dtype=np.int64).T
    order = np.random.default_rng(17).permutation(len(ts))
    calls,loads,parts = [],[],[]
    for r,b in enumerate(BUDGETS):
        ids = jv._part(order,ns,ts,r,6,BUDGETS,stage=stage)
        parts.append(ids)
        total = work = 0
        for (t,n),count in Counter(shapes[i] for i in ids).items():
            total += _calls(stage,t,n,count,b)
            if stage == "root" and n == 1:
                continue
            while count:
                k,cost = jv._batch_cost(stage,t,n,b,count)
                work += cost
                count -= k
        calls.append(total)
        loads.append(work)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.sort(order))
    assert max(loads) < min(loads)*1.04
    # Largest per-rank model call count in the previous area-only schedule.
    previous = 31650 if stage == "point" else 29533
    assert max(calls) < previous*.6
    if stage == "point":
        assert len(parts[4]) < 300
