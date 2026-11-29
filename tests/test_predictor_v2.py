import sys, json
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from ml.predictor_v2 import predict_wvtr, estimate_otr_baseline, predict_barrier_v2


def test_json_model_reproduces_sklearn_pipeline_exactly():
    """The dependency-free JSON predictor must equal the fitted sklearn pipeline on every training row."""
    from common import get_task
    X, y, g = get_task("WVTR", True)
    expected = np.load(ROOT / "results" / "_wvtr_sklearn_pred_check.npy")
    got = np.array([predict_wvtr(r.base_material, r.material_type, r.secondary_material, r.thickness_um,
                                 r.temperature_C, r.RH_pct)["log10_value"] for r in X.itertuples()])
    assert np.allclose(got, expected, atol=1e-9)


def test_interval_brackets_point_estimate_and_widens():
    a = predict_wvtr("polylactic acid", "individual", "none", 50, 23, 50, interval=0.5)
    b = predict_wvtr("polylactic acid", "individual", "none", 50, 23, 50, interval=0.9)
    assert a["low"] < a["value"] < a["high"]
    assert b["high"] / b["low"] > a["high"] / a["low"]


def test_unknown_material_and_out_of_domain_are_flagged():
    r = predict_wvtr("unobtainium", "individual", "none", 5000, 23, 50)
    assert any("not in the training vocabulary" in w for w in r["warnings"])
    assert any("outside the training range" in w for w in r["warnings"])


@pytest.mark.parametrize("kw", [dict(thickness_um=0), dict(thickness_um=float("nan")), dict(RH_pct=120),
                                dict(temperature_C=500), dict(thickness_um=True)])
def test_invalid_inputs_raise(kw):
    with pytest.raises(ValueError):
        predict_wvtr("polylactic acid", **kw)


def test_bad_interval_rejected():
    with pytest.raises(ValueError):
        predict_wvtr("polylactic acid", interval=0.95)


def test_otr_baseline_scales_inversely_with_thickness_and_is_labelled_baseline():
    a, b = estimate_otr_baseline(50), estimate_otr_baseline(100)
    assert a["value"] == pytest.approx(2 * b["value"], rel=1e-9)
    assert b["status"] == "baseline_only" and b["model"] == "physics_only_baseline"


def test_combined_call_returns_both_targets():
    out = predict_barrier_v2("polypropylene", thickness_um=30)
    assert set(out) == {"WVTR", "OTR"}
