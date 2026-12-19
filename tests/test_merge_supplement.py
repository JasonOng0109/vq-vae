import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_merge_supplement_joins_variants_in_order():
    spec2 = importlib.util.spec_from_file_location("ms", ROOT / "scripts/merge_supplement.py")
    ms = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ms)
    a = {"meta": {"seconds_total": 5.0}, "variants": {"AE": {"x": 1}}}
    b = {"meta": {"seconds_total": 9.0}, "variants": {"V1-requant": {"x": 2}}}
    out = ms.join([a, b])
    assert list(out["variants"]) == ["V1-requant", "AE"] and out["meta"]["seconds_total"] == 9.0
    with pytest.raises(AssertionError):
        ms.join([a, {"meta": {"seconds_total": 1.0}, "variants": {"AE": {"x": 3}}}])
