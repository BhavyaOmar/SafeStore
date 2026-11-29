
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

"""
LEGACY predictor (v1).  Wraps the original Random Forest pickles in models/*.pkl.

Known limits (see reports/INVESTIGATION_REPORT.md):
  * pickles were written with scikit-learn 1.6.0 and fail to load on newer releases (requirements-legacy.txt);
  * deployed models were trained on 100% of measured rows and never evaluated on held-out papers;
  * under paper-held-out validation they do not beat a mean predictor for OTR and only weakly for WVTR.
Prefer ml.predictor_v2 for anything new.
"""
_models = {}


def _load():
    if not _models:
        try:
            _models["otr"] = joblib.load(MODEL_DIR / "otr_final_model.pkl")
            _models["wvtr"] = joblib.load(MODEL_DIR / "wvtr_final_model.pkl")
        except Exception as exc:  # fail loudly, not silently
            raise RuntimeError(
                "Legacy pickles could not be loaded (they need scikit-learn==1.6.0, see requirements-legacy.txt). "
                "Use ml.predictor_v2 instead.") from exc
    return _models["otr"], _models["wvtr"]


def predict_barrier_properties(
    base_material,
    material_type,
    secondary_material,
    thickness_um,
    temperature_C=23,
    RH_pct=50,
    is_native_standard=False,
    thickness_is_assumed=False,
):
    input_data = pd.DataFrame([{
        "base_material": base_material,
        "material_type": material_type,
        "secondary_material": secondary_material,
        "thickness_um": thickness_um,
        "temperature_C": temperature_C,
        "RH_pct": RH_pct,
        "is_native_standard": is_native_standard,
        "thickness_is_assumed": thickness_is_assumed,
    }])

    otr_model, wvtr_model = _load()
    otr_log = otr_model.predict(input_data)[0]
    wvtr_log = wvtr_model.predict(input_data)[0]

    otr = float(10 ** otr_log)
    wvtr = float(10 ** wvtr_log)

    if not np.isfinite(otr) or not np.isfinite(wvtr):
        raise ValueError("Model returned an invalid prediction.")

    return {
        "predicted_OTR_cm3_m2_day": otr,
        "predicted_WVTR_g_m2_day": wvtr,
    }
