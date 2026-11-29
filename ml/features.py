"""
Row-wise feature construction shared by training (experiments/) and inference (ml/predictor_v2.py).

Everything here is deterministic and stateless: a row's features depend only on that row, so
using these transforms outside a cross-validation Pipeline cannot leak information between rows.
No scikit-learn is needed at inference time; if scikit-learn is installed the builder is a
proper sklearn transformer so it can sit inside a Pipeline during training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:                                      # training-time convenience only
    from sklearn.base import BaseEstimator, TransformerMixin
except Exception:                         # pragma: no cover - inference without sklearn
    class BaseEstimator:                  # minimal stand-ins
        def get_params(self, deep=True):
            return {k: v for k, v in self.__dict__.items() if not k.endswith("_")}
        def set_params(self, **p):
            self.__dict__.update(p); return self
    class TransformerMixin:
        pass

# --------------------------------------------------------------------------- #
# Domain lookups (hand-written, documented, deterministic).
# They encode chemistry knowledge (what kind of polymer is this?), NOT dataset statistics.
# --------------------------------------------------------------------------- #
MATERIAL_CLASS = {
    # petrochemical / synthetic films
    "polypropylene": "synthetic", "polyethylene": "synthetic", "HDPE": "synthetic",
    "LDPE": "synthetic", "polyethylene terephthalate": "synthetic",
    "polyurethane": "synthetic", "polysulfone": "synthetic",
    "polyvinyl chloride": "synthetic", "polyvinylidene chloride": "synthetic",
    "poly(n-butyl methacrylate)": "synthetic", "EVOH": "synthetic",
    # bio-based polyesters
    "polylactic acid": "bio_polyester", "PHBV": "bio_polyester",
    # polysaccharide-based (hydrophilic)
    "starch": "polysaccharide", "oat starch": "polysaccharide",
    "corn starch": "polysaccharide", "amylose": "polysaccharide",
    "methylcellulose": "polysaccharide", "microfibrillated cellulose": "polysaccharide",
    "chitosan": "polysaccharide", "agar": "polysaccharide",
    "locust bean gum": "polysaccharide", "psyllium hydrocolloid": "polysaccharide",
    "soluble soybean polysaccharide": "polysaccharide", "cellophane": "polysaccharide",
    # protein-based (hydrophilic)
    "fish gelatin": "protein", "SPI": "protein", "wheat gluten": "protein",
    "whey protein isolate": "protein", "denatured whey protein isolate": "protein",
    # paper / board
    "paper": "paper", "paperboard": "paper", "greaseproof paper": "paper",
    # fruit / vegetable puree films
    "carrot puree": "puree", "fruit": "puree",
}
HYDROPHILIC = {"polysaccharide", "protein", "puree"}

SECONDARY_CLASS = {
    "OMMT": "clay_silica", "montmorillonite": "clay_silica", "NaMMT": "clay_silica",
    "silica": "clay_silica",
    "CNC, Ag": "nano_filler", "sCNC, Ag": "nano_filler", "Ag": "nano_filler",
    "PLA, Al2O3": "nano_filler",
    "palmitic acid": "lipid", "stearic acid": "lipid",
}  # everything else that is non-null -> "biopolymer_additive"; null -> "none"


def secondary_class(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or v == "Unknown" or v == "none":
        return "none"
    return SECONDARY_CLASS.get(v, "biopolymer_additive")



FEATURE_LEVELS = ["original", "no_flags", "logthick", "class", "class_env", "class_env_base"]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Stateless, row-wise feature construction (cannot leak across rows)."""

    def __init__(self, level: str = "original"):
        self.level = level

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        out = pd.DataFrame(index=X.index)
        lvl = self.level
        base_cats = ["base_material", "material_type", "secondary_material"]
        if lvl == "original":
            for c in base_cats:
                out[c] = X[c].astype(object)
            for c in ("thickness_um", "temperature_C", "RH_pct"):
                out[c] = X[c].astype(float)
            out["is_native_standard"] = X["is_native_standard"].astype(float)
            out["thickness_is_assumed"] = X["thickness_is_assumed"].astype(float)
            return out
        if lvl == "no_flags":           # drop provenance flags (not knowable for a new material)
            for c in base_cats:
                out[c] = X[c].astype(object)
            for c in ("thickness_um", "temperature_C", "RH_pct"):
                out[c] = X[c].astype(float)
            return out
        if lvl == "logthick":           # + log thickness (barrier ~ 1/thickness)
            for c in base_cats:
                out[c] = X[c].astype(object)
            out["log10_thickness"] = np.log10(X["thickness_um"].astype(float))
            out["temperature_C"] = X["temperature_C"].astype(float)
            out["RH_pct"] = X["RH_pct"].astype(float)
            return out
        # ---- domain-informed material representation ------------------------
        mat_cls = X["base_material"].map(MATERIAL_CLASS).fillna("other")
        sec_cls = X["secondary_material"].map(secondary_class)
        out["material_class"] = mat_cls.astype(object)
        out["material_type"] = X["material_type"].astype(object)
        out["secondary_class"] = sec_cls.astype(object)
        out["log10_thickness"] = np.log10(X["thickness_um"].astype(float))
        out["temperature_C"] = X["temperature_C"].astype(float)
        out["RH_pct"] = X["RH_pct"].astype(float)
        if lvl == "class":
            return out
        # ---- + physically motivated environment terms ----------------------
        hydro = mat_cls.isin(HYDROPHILIC).astype(float)
        out["is_hydrophilic"] = hydro
        out["inv_T_1000"] = 1000.0 / (X["temperature_C"].astype(float) + 273.15)   # Arrhenius
        out["RH_x_hydrophilic"] = X["RH_pct"].astype(float) * hydro / 100.0
        out["is_synthetic"] = (mat_cls == "synthetic").astype(float)
        if lvl == "class_env":
            return out
        if lvl == "class_env_base":     # + raw base_material one-hot (tests the leakage hypothesis)
            out["base_material"] = X["base_material"].astype(object)
            return out
        raise ValueError(f"unknown feature level {lvl}")


FEATURE_LEVELS = ["original", "no_flags", "logthick", "class", "class_env", "class_env_base"]


