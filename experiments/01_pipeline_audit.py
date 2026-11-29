"""
Phase 1 - ML pipeline audit (static + data checks that need no old pickles).

Outputs
  results/audit_pipeline_checks.csv   one row per check: id, area, finding, evidence, severity
  results/audit_dataset_provenance.csv  schema / corruption comparison of the committed CSVs
"""
import ast
import re
import numpy as np
import pandas as pd
from common import ROOT, RESULTS, TARGETS, load_db, get_task

checks = []


def add(cid, area, finding, evidence, severity):
    checks.append(dict(id=cid, area=area, finding=finding, evidence=evidence, severity=severity))


# ------------------------------------------------------------------ data files
db = load_db()
master = pd.read_csv(ROOT / "clean_data" / "clean_master_dataset.csv")
prov = []
for name, df in [("data/packaging_materials_db.csv", pd.read_csv(ROOT / "data" / "packaging_materials_db.csv")),
                 ("clean_data/clean_master_dataset.csv", master),
                 ("clean_data/ml_packaging_standard_conditions.csv", pd.read_csv(ROOT / "clean_data" / "ml_packaging_standard_conditions.csv")),
                 ("clean_data/ml_paired_formulations_strict.csv", pd.read_csv(ROOT / "clean_data" / "ml_paired_formulations_strict.csv"))]:
    obj = df.select_dtypes(include=["object", "string"])
    pat = re.compile(r"^'.'.?'")                  # char-separated pattern such as 'E'V'O'H'
    n_cells = obj.notna().sum().sum()
    n_bad = sum(obj[c].dropna().astype(str).str.match(pat).sum() for c in obj.columns)
    prov.append(dict(file=name, rows=len(df), has_estimated_flags=("OTR_is_estimated" in df.columns),
                     has_thickness_assumed_flag=("thickness_is_assumed" in df.columns),
                     char_separated_text_cells=int(n_bad), text_cells=int(n_cells),
                     pct_corrupted=round(100 * n_bad / max(n_cells, 1), 1)))
pd.DataFrame(prov).to_csv(RESULTS / "audit_dataset_provenance.csv", index=False)
bad = prov[1]
add("D1", "data", "clean_master_dataset.csv is NOT the table the models were trained on",
    f"{bad['rows']} rows, no *_is_estimated / thickness_is_assumed / is_native_standard columns, "
    f"{bad['pct_corrupted']}% of text cells are character-separated (e.g. 'E'V'O'H'). "
    "The only committed table that carries the model's 8 input columns is data/packaging_materials_db.csv (171 rows).",
    "high")
n_cmc = int(master["secondary_material"].astype(str).str.contains("°C'M'°C").sum())
add("D2", "data", "Text-cleaning bug rewrites every capital 'C' as '°C' (CMC -> °CM°C)",
    f"data_cleaning.ipynb::clean_encoding_text does val.replace('C','°C'); {n_cmc} rows of clean_master_dataset.csv carry the mangled label.",
    "medium")

# ------------------------------------------------------------------ target sets
for tname, t in TARGETS.items():
    all_df, y_all, g_all = get_task(tname, measured_only=False)
    me_df, y_me, g_me = get_task(tname, measured_only=True)
    add(f"D3-{tname}", "data", f"{tname}: very small, heavily source-clustered training set",
        f"{len(all_df)} usable rows ({len(me_df)} measured, {len(all_df)-len(me_df)} flagged estimated) from "
        f"{all_df['doc'].nunique()} papers ({me_df['doc'].nunique()} with measured rows); "
        f"largest paper contributes {me_df['doc'].value_counts().iloc[0]} of the {len(me_df)} measured rows.",
        "high")
    add(f"D4-{tname}", "data", f"{tname}: 'estimated' targets contain physically impossible values",
        f"log10 range of estimated rows = [{y_all[all_df[t['est']].to_numpy()].min():.1f}, "
        f"{y_all[all_df[t['est']].to_numpy()].max():.1f}] vs measured [{y_me.min():.1f}, {y_me.max():.1f}]. "
        "The original evaluation (model_evaluation.csv) mixed these into the test set.",
        "high")

# one-paper-one-material identifiability
gm = db.groupby("base_material")["doc"].nunique()
single = gm[gm == 1].index
share = db["base_material"].isin(single).mean()
add("D5", "leakage", "base_material is almost a paper identifier",
    f"{len(single)} of {len(gm)} base_material values occur in exactly one paper, covering {100*share:.0f}% of rows. "
    "Materials/types/secondary materials were extracted from the PAPER TITLE by an NLP rule (data_cleaning.ipynb cell 20), "
    "so one-hot material columns let a tree model memorise 'which paper is this' - which cannot generalise to a new paper.",
    "high")

keys = ["doc", "base_material", "material_type", "secondary_material", "thickness_um", "temperature_C", "RH_pct"]
dup_rows = int(db.duplicated(subset=keys, keep=False).sum())
add("D6", "data", "Row inflation from OTR x WVTR cartesian pairing",
    f"{dup_rows} of {len(db)} rows share paper+formulation+conditions with another row; data_cleaning.ipynb cell 28 "
    "builds every (OTR, WVTR) pair inside a group, so one measurement can appear several times.", "medium")
add("D7", "data", "Thickness is imputed to 100 um for many rows",
    f"{int(db['thickness_is_assumed'].sum())} rows flagged thickness_is_assumed; {int((db['thickness_um']==100).sum())} rows have thickness exactly 100 um.",
    "medium")
add("D8", "units", "Water-vapour permeability -> WVTR conversion uses a 1 atm pressure difference",
    "convert_to_standard_wvtr multiplies by 101,325 Pa. Water-vapour driving force is the vapour-pressure difference "
    "(about 3.2 kPa at 25 C for 100% -> 0% RH), roughly 30x smaller. WVTR derived from permeability is therefore "
    "inflated by about 1.5 log10 units; measured-row median WVTR in the table is ~2.3e4 g/m2/day, "
    "far above what commercial films show (~1-100 g/m2/day).", "high")

# ------------------------------------------------------------------ code-level checks
app_src = (ROOT / "app.py").read_text()
eng_src = (ROOT / "ml" / "engine.py").read_text()
req = (ROOT / "requirements.txt").read_text()
tree = ast.parse(app_src)
imports = {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)} | \
          {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
uses_pd = "pd." in app_src
add("C1", "app", "app.py calls pd.read_csv but never imports pandas",
    f"pandas imported: {'pandas' in imports}; 'pd.' used: {uses_pd}. The call sits in try/except Exception, so the "
    "NameError is swallowed and DATA_REPORT is silently always [].", "medium")
n_calls = len(re.findall(r"predict_barrier_properties\(", eng_src))
add("C2", "integration", "engine.py imports the ML predictor but never calls it",
    f"predict_barrier_properties( appears {n_calls}x in engine.py (import only); HAS_ML_PREDICTOR is never read. "
    "app.py imports only ml.engine, so NO ML prediction reaches the web app. All shown OTR/WVTR/shelf-life numbers "
    "come from catalog constants and rule-based formulas.", "high")
rec_used = any("recommender" in p.read_text() for p in [ROOT / "app.py", ROOT / "ml" / "engine.py"])
add("C3", "integration", "ml/recommender.py is orphaned from the application",
    f"Imported by app.py or engine.py: {rec_used}. It ranks rows of the literature dataset (bio-films, lab papers) while "
    "the engine ranks 12 hand-written commercial structures (PET/Alu/PE, BOPP...). The two material spaces barely overlap.",
    "medium")
add("C4", "reproducibility", "Pickles are tied to scikit-learn 1.6.0; requirements.txt only says scikit-learn>=1.3.0",
    "On scikit-learn >= 1.7 joblib.load fails (_RemainderColsList). Because engine.py wraps the import in try/except, "
    "the failure would be hidden.", "high")
add("C5", "security", "Hard-coded Flask SECRET_KEY and debug=True on 0.0.0.0",
    "app.py last lines / config. Acceptable for a hackathon demo, not for deployment.", "low")

# ------------------------------------------------------------------ training-code checks (from notebooks)
add("T1", "evaluation", "Reported metrics do not describe the deployed models",
    "model_evaluation.csv evaluates models fitted on rows INCLUDING estimated targets (otr_model.pkl / wvtr_model.pkl). "
    "The deployed *_final_model.pkl were trained on measured rows only, on 100% of the data, and have no held-out score.",
    "high")
add("T2", "evaluation", "'OTR' and 'OTR_Tuned' rows in model_evaluation.csv are the same model",
    "auditdata.ipynb cell 21 re-loads models/otr_model.pkl (the tuned model saved in cell 19) into the variable "
    "otr_model; cell 26 then scores that variable twice. Identical numbers confirm it (see audit_deployed_models.csv).",
    "medium")
add("T3", "evaluation", "Single 80/20 group split on 4-5 test papers; 75% of WVTR test rows are estimated values",
    "Run 01b_audit_deployed_models.py; the split reproduces the CSV to 3 decimals. One split of ~5 papers has huge variance "
    "(see 05_rigorous_validation.py).", "high")
add("T4", "evaluation", "Dummy baseline computed but never saved or compared",
    "evaluate_baseline() fits DummyRegressor on a feature called 'target' (harmless for a mean predictor) and prints, "
    "but results/model_evaluation.csv has no baseline row.", "medium")
add("T5", "model", "Only one model family (Random Forest) was tried; tuned grid is tiny",
    "GridSearchCV over RandomForest only; the CV objective (GroupKFold MAE on the mixed measured+estimated rows) differs from the final fit.",
    "medium")
add("T6", "model", "Provenance flags are used as predictive features",
    "is_native_standard and thickness_is_assumed describe how the row was PROCESSED, not the material. "
    "They are unknowable for a new candidate material at inference time (predictor.py defaults both to False).", "medium")
add("T7", "model", "Deployed models underfit their own training data",
    "In-sample on measured rows: OTR R2 = 0.31, MAE 1.18 log10 (min_samples_leaf=6 on 44 rows). See audit_deployed_models.csv.",
    "medium")
add("T8", "recommender", "recommender.py scores the very rows the final models were trained on",
    "Candidates = rows of packaging_materials_db.csv; final models were fit on those rows' measured targets, so "
    "'predictions' for them are in-sample and say nothing about unseen materials.", "high")
add("T9", "recommender", "Thresholds are illustrative and one 'barrier_score' is lower-is-better",
    "FOOD_REQUIREMENTS = 3 invented categories (dry / moisture-sensitive / oxidation-sensitive); the explanation text already "
    "says 'illustrative' but the README does not. The engine uses a different threshold logic (commodity-specific).", "medium")

out = pd.DataFrame(checks)
out.to_csv(RESULTS / "audit_pipeline_checks.csv", index=False)
pd.set_option("display.width", 220, "display.max_colwidth", 140)
print(out[["id", "area", "severity", "finding"]].to_string(index=False))
print(pd.DataFrame(prov).to_string(index=False))
