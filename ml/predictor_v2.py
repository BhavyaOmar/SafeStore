"""
Barrier-property estimates, version 2 (honest-by-construction).

What this module is
-------------------
* WVTR  : a small Ridge regression (models/v2/wvtr_ridge_v2.json) trained on 71 measured rows from
          16 papers.  Validated ONLY with paper-held-out cross-validation.  Output is a coarse,
          order-of-magnitude estimate and ALWAYS comes with an interval.
* OTR   : a physics-only baseline  (log10 OTR = mean log10 P - log10 thickness).  No machine-learning
          model beat this baseline under paper-held-out validation, so none is shipped.

What this module is not
-----------------------
* Not a replacement for lab testing (ASTM D3985 / F1249 / E96).
* Not wired into ml/engine.py (the web app's recommender is rule-based; see docs/ENGINE_PROVENANCE.md).
* Not valid for multilayer laminates (PET/Alu/PE ...) - the training data are single films and
  coatings from 31 academic papers, and units were converted from permeability coefficients.

The JSON models need only numpy + pandas at inference time (no pickle, no scikit-learn version lock).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from ml.features import FeatureBuilder, MATERIAL_CLASS

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "v2"
_LEVELS = {0.5: "0.5", 0.8: "0.8", 0.9: "0.9"}


@lru_cache(maxsize=None)
def _load(name: str) -> Dict[str, Any]:
    with open(MODEL_DIR / name, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _check_interval(interval: float) -> str:
    if interval not in _LEVELS:
        raise ValueError(f"interval must be one of {sorted(_LEVELS)}")
    return _LEVELS[interval]


def _validate(thickness_um, temperature_C, RH_pct):
    for name, v in (("thickness_um", thickness_um), ("temperature_C", temperature_C), ("RH_pct", RH_pct)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite number")
    if thickness_um <= 0:
        raise ValueError("thickness_um must be > 0")
    if not 0 <= RH_pct <= 100:
        raise ValueError("RH_pct must be between 0 and 100")
    if not -40 <= temperature_C <= 100:
        raise ValueError("temperature_C must be between -40 and 100")


def predict_wvtr(base_material: str, material_type: str = "individual", secondary_material: str = "none",
                 thickness_um: float = 100.0, temperature_C: float = 25.0, RH_pct: float = 50.0,
                 interval: float = 0.8) -> Dict[str, Any]:
    """Experimental WVTR estimate (g/m2/day) with an empirical paper-held-out interval."""
    spec = _load("wvtr_ridge_v2.json")
    half = spec["interval_half_width_log10"][_check_interval(interval)]
    _validate(thickness_um, temperature_C, RH_pct)

    row = pd.DataFrame([dict(base_material=base_material, material_type=material_type,
                             secondary_material=secondary_material or "none", thickness_um=float(thickness_um),
                             temperature_C=float(temperature_C), RH_pct=float(RH_pct))])
    F = FeatureBuilder(spec["feature_level"]).transform(row)

    x = []
    for col in spec["cat_cols"]:
        val = str(F[col].iloc[0])
        x.extend(1.0 if val == c else 0.0 for c in spec["categories"][col])
    for col, med, mu, sd in zip(spec["num_cols"], spec["num_impute"], spec["num_mean"], spec["num_scale"]):
        v = F[col].iloc[0]
        v = med if pd.isna(v) else float(v)
        x.append((v - mu) / sd)
    log10_pred = float(np.dot(np.asarray(x), np.asarray(spec["coef"])) + spec["intercept"])

    warnings = ["Experimental: validated only by paper-held-out CV on 71 rows / 16 papers; typical error is about "
                "one order of magnitude."]
    mat_class = MATERIAL_CLASS.get(base_material, "other")
    if mat_class == "other":
        warnings.append(f"base_material '{base_material}' is not in the training vocabulary; estimate is unreliable.")
    dom = spec["domain"]
    for key, v in (("thickness_um", thickness_um), ("temperature_C", temperature_C), ("RH_pct", RH_pct)):
        lo, hi = dom[key]
        if not lo <= v <= hi:
            warnings.append(f"{key}={v} is outside the training range [{lo:g}, {hi:g}].")
    return dict(target="WVTR", unit=spec["unit"], value=10 ** log10_pred, log10_value=log10_pred,
                low=10 ** (log10_pred - half), high=10 ** (log10_pred + half), interval_level=interval,
                material_class=mat_class, model="ridge_class_env_v2", status=spec["status"], warnings=warnings)


def estimate_otr_baseline(thickness_um: float = 100.0, interval: float = 0.8) -> Dict[str, Any]:
    """Physics-only prior for OTR (cm3/m2/day).  Not machine learning, and not material-specific."""
    spec = _load("otr_baseline_v2.json")
    half = spec["interval_half_width_log10"][_check_interval(interval)]
    _validate(thickness_um, 23.0, 50.0)
    log10_pred = spec["mean_log10_P"] - math.log10(thickness_um)
    return dict(target="OTR", unit=spec["unit"], value=10 ** log10_pred, log10_value=log10_pred,
                low=10 ** (log10_pred - half), high=10 ** (log10_pred + half), interval_level=interval,
                material_class=None, model="physics_only_baseline", status=spec["status"],
                warnings=["Baseline only: the same value is returned for every material of a given thickness. "
                          "No ML model beat this under paper-held-out validation."])


def predict_barrier_v2(base_material: str, material_type: str = "individual", secondary_material: str = "none",
                       thickness_um: float = 100.0, temperature_C: float = 25.0, RH_pct: float = 50.0,
                       interval: float = 0.8) -> Dict[str, Any]:
    return dict(WVTR=predict_wvtr(base_material, material_type, secondary_material, thickness_um,
                                  temperature_C, RH_pct, interval),
                OTR=estimate_otr_baseline(thickness_um, interval))
