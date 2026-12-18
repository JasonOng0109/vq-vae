import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("pp", ROOT / "scripts/patch_wilcoxon_p.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def _v(p, stat=3.0, x=0.5):
    return {"H1": {"d_grad": {"flip_rate": {"value": x, "ci": [0.1, 0.9]}, "wilcoxon_vs_d_rand": {"statistic": stat, "p": p}}},
            "seconds": 10.0}


def test_patch_changes_only_p():
    old, new = {"variants": {"AE": _v(0.0)}}, {"variants": {"AE": _v(4.7e-74)}}
    out, changed = pp.patch(old, new)
    assert out["variants"]["AE"]["H1"]["d_grad"]["wilcoxon_vs_d_rand"]["p"] == 4.7e-74
    assert changed == [("AE", "H1.d_grad.wilcoxon_vs_d_rand.p", 0.0, 4.7e-74)]
    assert old["variants"]["AE"]["H1"]["d_grad"]["wilcoxon_vs_d_rand"]["p"] == 0.0  # input not changed


def test_patch_refuses_any_other_difference():
    with pytest.raises(AssertionError):
        pp.patch({"variants": {"AE": _v(0.0)}}, {"variants": {"AE": _v(1e-9, x=0.51)}})
    with pytest.raises(AssertionError):
        pp.patch({"variants": {"AE": _v(0.0)}}, {"variants": {"AE": _v(1e-9, stat=4.0)}})


def test_patch_ignores_seconds_and_skipped_variants():
    old = {"variants": {"AE": _v(0.1), "V1-requant": {"skipped": "gate G2 failed"}}}
    new = {"variants": {"AE": dict(_v(0.1), seconds=99.0)}}
    out, changed = pp.patch(old, new)
    assert changed == [] and out == old
