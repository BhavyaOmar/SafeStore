"""
Phase 1b - Audit of the ORIGINAL deployed pickles (models/*.pkl).

Why a separate script?  The pickles were written with scikit-learn 1.6.0 and
cannot be unpickled by newer releases (``_RemainderColsList`` was removed).
Run this file inside an environment with ``scikit-learn==1.6.0``:

    python -m venv .venv-legacy && .venv-legacy/bin/pip install -r requirements-legacy.txt
    .venv-legacy/bin/python experiments/01b_audit_deployed_models.py

It answers four questions:
  1. Can we reproduce the numbers in results/model_evaluation.csv?
  2. Which model object did each row of that CSV actually evaluate?
  3. How good are the *deployed* ("final") models on data they never saw?
  4. How good are they on the data they were trained on (in-sample)?
"""
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
FEATS = ["base_material", "material_type", "secondary_material", "thickness_um",
         "temperature_C", "RH_pct", "is_native_standard", "thickness_is_assumed"]
TASKS = {
    "OTR": ("OTR_cm3_m2_day", "OTR_is_estimated", "otr"),
    "WVTR": ("WVTR_g_m2_day", "WVTR_is_estimated", "wvtr"),
}


def metrics(y, p):
    return dict(n=len(y), MAE=mean_absolute_error(y, p),
                RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=r2_score(y, p))


def main():
    db = pd.read_csv(ROOT / "data" / "packaging_materials_db.csv")
    rows, notes = [], {}
    for name, (tcol, ecol, tag) in TASKS.items():
        df = db[db[tcol].notna() & (db[tcol] > 0)].copy()
        df["target"] = np.log10(df[tcol])

        # --- 1. replicate the notebook's single 80/20 split (GroupShuffleSplit, seed 42)
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                      .split(df, groups=df["doc"]))
        test = df.iloc[te]
        notes[f"{name}_replicated_split"] = dict(
            n_train=len(tr), n_test=len(te),
            test_docs=int(test["doc"].nunique()),
            test_estimated_share=float(test[ecol].mean()))

        tuned = joblib.load(ROOT / "models" / f"{tag}_model.pkl")          # saved in notebook cell 19
        final = joblib.load(ROOT / "models" / f"{tag}_final_model.pkl")   # measured-only, all rows
        notes[f"{name}_tuned_params"] = {k: v for k, v in tuned.named_steps["model"].get_params().items()
                                         if k in ("n_estimators", "max_depth", "min_samples_leaf", "max_features")}
        notes[f"{name}_final_params"] = {k: v for k, v in final.named_steps["model"].get_params().items()
                                         if k in ("n_estimators", "max_depth", "min_samples_leaf", "max_features")}

        rows.append(dict(model=f"{name} model.pkl (tuned) on original 20% test split",
                         **metrics(test["target"], tuned.predict(test[FEATS]))))
        # --- 2. final model evaluated on the same test rows: they were in its training set
        meas = df[~df[ecol]]
        rows.append(dict(model=f"{name} final_model.pkl on ALL measured rows (IN-SAMPLE)",
                         **metrics(meas["target"], final.predict(meas[FEATS]))))
        # --- 3. final model on the rows it never saw (estimated targets)
        est = df[df[ecol]]
        rows.append(dict(model=f"{name} final_model.pkl on estimated-target rows (never trained on)",
                         **metrics(est["target"], final.predict(est[FEATS]))))

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "audit_deployed_models.csv", index=False)
    (ROOT / "results" / "audit_deployed_models_notes.json").write_text(json.dumps(notes, indent=2, default=float))
    pd.set_option("display.width", 200, "display.max_colwidth", 90)
    print(out.round(3).to_string(index=False))
    print(json.dumps(notes, indent=2, default=float))
    print("\nOriginal results/model_evaluation.csv for comparison:")
    print(pd.read_csv(ROOT / "results" / "model_evaluation.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
