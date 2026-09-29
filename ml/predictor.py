
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

otr_model = joblib.load(MODEL_DIR / "otr_final_model.pkl")
wvtr_model = joblib.load(MODEL_DIR / "wvtr_final_model.pkl")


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
