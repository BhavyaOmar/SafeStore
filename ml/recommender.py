"""
LEGACY prototype: ranks literature rows by predicted barrier values.  NOT used by app.py / engine.py.

Read before presenting:
  * The three food categories and their OTR/WVTR limits are ILLUSTRATIVE (invented for a demo), not standards.
  * Candidates are the rows of data/packaging_materials_db.csv, i.e. the very rows the v1 models were trained on,
    so the "predictions" are largely in-sample; this module cannot recommend a material it has not already seen.
  * The material space (bio-films and coatings from 31 papers) differs from the engine's catalog
    (commercial laminates such as PET/Alu/PE), so the two systems are not interchangeable.
  * Underlying v1 models are not validated on unseen papers (reports/INVESTIGATION_REPORT.md).
"""

from pathlib import Path
import pandas as pd

from ml.predictor import predict_barrier_properties

PROJECT_ROOT = Path(__file__).resolve().parent.parent

materials_db = pd.read_csv(
    PROJECT_ROOT / "data" / "packaging_materials_db.csv"
)

FOOD_REQUIREMENTS = {
    "dry_food": {
        "max_otr": 10.0,
        "max_wvtr": 10.0,
    },
    "moisture_sensitive_food": {
        "max_otr": 10.0,
        "max_wvtr": 5.0,
    },
    "oxidation_sensitive_food": {
        "max_otr": 1.0,
        "max_wvtr": 10.0,
    },
}

VALIDATION_WARNING = (
    "Experimental prototype: predictions are based on limited data "
    "and illustrative thresholds. Verify packaging performance through "
    "laboratory testing before practical use."
)


def recommend_packaging_ml(food_type, top_n=5):
    if food_type not in FOOD_REQUIREMENTS:
        raise ValueError(f"Unknown food category: {food_type}")

    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer.")

    limits = FOOD_REQUIREMENTS[food_type]

    candidates = materials_db.dropna(
        subset=["base_material", "thickness_um"]
    ).copy()

    candidates = candidates.drop_duplicates(
        subset=[
            "base_material",
            "material_type",
            "secondary_material",
            "thickness_um",
            "temperature_C",
            "RH_pct",
        ]
    )

    results = []

    for _, material in candidates.iterrows():
        prediction = predict_barrier_properties(
            base_material=material["base_material"],
            material_type=(
                material["material_type"]
                if pd.notna(material["material_type"])
                else "Unknown"
            ),
            secondary_material=(
                material["secondary_material"]
                if pd.notna(material["secondary_material"])
                else "Unknown"
            ),
            thickness_um=float(material["thickness_um"]),
            temperature_C=(
                float(material["temperature_C"])
                if pd.notna(material["temperature_C"])
                else 23
            ),
            RH_pct=(
                float(material["RH_pct"])
                if pd.notna(material["RH_pct"])
                else 50
            ),
            is_native_standard=(
                bool(material["is_native_standard"])
                if pd.notna(material["is_native_standard"])
                else False
            ),
            thickness_is_assumed=(
                bool(material["thickness_is_assumed"])
                if pd.notna(material["thickness_is_assumed"])
                else False
            ),
        )

        otr = prediction["predicted_OTR_cm3_m2_day"]
        wvtr = prediction["predicted_WVTR_g_m2_day"]

        # Keep only candidates satisfying both illustrative limits.
        if otr <= limits["max_otr"] and wvtr <= limits["max_wvtr"]:
            score = (
                otr / limits["max_otr"]
                + wvtr / limits["max_wvtr"]
            ) / 2

            results.append({
                "base_material": material["base_material"],
                "secondary_material": (
                    material["secondary_material"]
                    if pd.notna(material["secondary_material"])
                    else "Unknown"
                ),
                "thickness_um": float(material["thickness_um"]),
                "predicted_OTR": otr,
                "predicted_WVTR": wvtr,
                "barrier_score": score,
                "explanation": (
                    f"Predicted OTR ({otr:.4g}) is within the "
                    f"illustrative limit ({limits['max_otr']}) "
                    f"and predicted WVTR ({wvtr:.4g}) is within "
                    f"the illustrative limit ({limits['max_wvtr']})."
                ),
                "warning": VALIDATION_WARNING,
                "evidence": "in-sample: candidate row was part of the model's training data",
            })

    results_df = pd.DataFrame(results)

    if results_df.empty:
        return results_df

    return (
        results_df
        .sort_values("barrier_score")
        .head(top_n)
        .reset_index(drop=True)
    )
