"""Independent SQLite reference for file-packed FP32 validation."""
import sqlite3

import numpy as np
import pytest

from shifted_attention.fast_scores import FastScores, empty_summary, summarize_scores
from shifted_attention.validation import SCHEMA, TiedScores, _score_summary


def check(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            check(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x,y in zip(a,b):
            check(x,y)
    elif isinstance(a, float):
        assert b == pytest.approx(a, abs=1e-13, rel=1e-13)
    else:
        assert a == b


@pytest.mark.parametrize("size", [1,7,65,100000])
@pytest.mark.parametrize("task", [0,1])
def test_exact_packed_scores_against_sql(tmp_path, size, task):
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    sql = TiedScores(db, task)
    paths = []
    rng = np.random.default_rng(811)
    for rank in range(4):
        paths.append(tmp_path/f"rank-{rank}.bin")
        dst = FastScores(paths[-1])
        for width in (1,4,128):
            for mode in (0,1,2,3):
                # Ties straddle files, strata and chunks. Include the next
                # float after 0.5 and signed zero to catch lossy encodings.
                s = np.asarray([0.,-0.,.5,np.nextafter(np.float32(.5),np.float32(1.)),1.]
                               + [.5]*8 + rng.random(3).tolist(),dtype=np.float32)
                y = rng.random(len(s))>.65 if mode else np.zeros(len(s),dtype=bool)
                sql.add(s,y,width,mode)
                dst.add(s,y,width,mode)
        dst.flush()
        assert paths[-1].stat().st_size == 8*12*16
    sql.flush()
    got = summarize_scores(paths, chunk_rows=size)
    for field,vals in ((None,[None]),("width",[1,4,128,32]),("mode",[0,1,2,3,12])):
        for value in vals:
            ref = _score_summary(db,task,field,value,calibration=field is None)
            check(ref, got[field,value])
    db.close()


def test_empty_and_corrupted(tmp_path):
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    f = tmp_path/"empty.bin"
    obj = FastScores(f)
    obj.add([],[],1,0)
    for invalid in (np.nan,np.inf,-.5,1.5):
        with pytest.raises(ValueError):
            obj.add([invalid],[0],1,0)
    obj.flush()
    assert summarize_scores([f])[None,None]==empty_summary(True)==_score_summary(db,1,calibration=True)
    assert empty_summary()==_score_summary(db,0)
    f.write_bytes(b"short")
    with pytest.raises(IOError):
        summarize_scores([f])
    db.close()
