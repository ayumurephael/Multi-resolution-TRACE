import json
import os
import pytest

from launch_joint.auto48 import changed,remaining,attempt_dir,verdict
from shifted_attention.joint_checks import bundle
from shifted_attention.joint_pack import pack_fast


def test_deadline_and_capacity():
    assert remaining(17,17)==172800
    assert remaining(17,172818)<0
    a=([19]*6,[100]*6)
    assert changed(None,a,0)
    assert not changed(a,a,45)
    assert changed(a,([26]+[19]*5,[100]*6),5)
    assert changed(a,a,3600)
    assert changed(a,([20]*6,[2]*6),15)  # 6 GiB recovered in total
    assert not changed(a,([19]*6,[2]*6),15)
    assert changed(a,([19]*6,[2]*6),181)


def test_ddp_fixture_is_really_packed():
    for rank in range(6):
        work=bundle(rank)[0]
        grouped=pack_fast(work,2)
        assert len(grouped)==len(work)-3
        assert grouped[0][1]["values"].shape[0]==4


@pytest.mark.skipif(os.name!="posix",reason="Linux deployment symlinks")
def test_retries_never_replace_a_formal_run(tmp_path):
    a=attempt_dir(tmp_path)
    (a/"not_admitted.json").write_text("{}")
    assert verdict(a,0)=="forecast"
    b=attempt_dir(tmp_path)
    assert b!=a and (tmp_path/"current-attempt").resolve()==b
    (b/"worker.log").write_text("Insufficient memory reserve")
    assert verdict(b,1)=="memory"
    (b/"worker.log").write_text("Mismatch")
    assert verdict(b,1)=="error"
    (b/"admission.json").write_text(json.dumps({"passed":False,"over_48h":True}))
    assert verdict(b,0)=="forecast"
    (b/"production").mkdir()
    (b/"production/run.json").write_text("{}")
    assert verdict(b,0)=="stopped"
    with pytest.raises(RuntimeError):
        attempt_dir(tmp_path)
    (b/"production/complete.json").write_text("{}")
    assert verdict(b,0)=="complete"
