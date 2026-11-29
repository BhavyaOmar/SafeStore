# SafeStore ML Investigation — Report

*Everything below is reproducible with `bash run_all_experiments.sh` (about 10 minutes, 1 CPU). Numbers are quoted
from `results/*.csv`; figures are in `reports/figures/`.*

## 0. Executive summary

| Question | Answer |
|---|---|
| Is the original negative R² a modelling bug? | No. It is a real result **plus** a badly designed evaluation. The test set was 4–5 papers, 75 % of the WVTR test rows were "estimated" values, and the reported scores belong to models that were never deployed. |
| Is OTR predictable from these features? | **No.** Under paper-held-out validation no ML configuration beats a mean predictor, and none beats a no-ML physics baseline (`OTR = P / thickness`). |
| Is WVTR predictable? | **Coarsely.** A small Ridge model gets MAE ≈ 1.0 log10 (nested CV; ≈ 0.8 before selection bias) vs 1.53 for the mean predictor. Typical error is about one order of magnitude. |
| Biggest hidden problems | (1) the app never calls the ML models; (2) "material" features are derived from paper titles, so they identify the paper; (3) 83–93 % of targets are *converted* permeability coefficients, and the WVTR conversion uses a 1 atm pressure difference (≈ 30× too large); (4) row-level CV overstates skill massively (WVTR R² 0.68 vs 0.14). |
| What can be claimed? | See `docs/INTERVIEW_TALKING_POINTS.md` §2. |

---

## Phase 1 — Pipeline audit  (`experiments/01_pipeline_audit.py`, `01b_audit_deployed_models.py`)

24 numbered findings are in `results/audit_pipeline_checks.csv`. The ones that change the story:

1. **Reproduction.** Re-running the notebook split (GroupShuffleSplit 20 %, seed 42) on the old pickles reproduces
   `model_evaluation.csv` to three decimals (OTR MAE 2.207 / R² −1.908; WVTR 0.794 / −0.215). So the data identity
   is confirmed: the training table is `data/packaging_materials_db.csv` (171 rows), **not** `clean_master_dataset.csv`
   (491 rows, no flag columns, 89 % of text cells corrupted into `'E'V'O'H'` form, and a `C → °C` replace bug that
   turns `CMC` into `°CM°C`).
2. **The CSV does not describe the deployed models.** The CSV rows `OTR` and `OTR_Tuned` are the same object
   (notebook cell 21 re-loads the tuned pickle into `otr_model`). The deployed `*_final_model.pkl` were fitted on 100 % of
   measured rows and have no held-out score. In-sample they only reach R² 0.31 (OTR) / 0.86 (WVTR).
3. **The evaluation mixed in "estimated" values**: log10 up to **19.5** for OTR (physically impossible).
4. **Single 80/20 split.** Across 200 random group splits the same protocol gives OTR R² median −0.40
   (10–90 %: −1.73 … −0.04) and WVTR median −0.90 (−3.91 … 0.19). The original numbers are one draw from a very wide
   distribution (`results/02_original_split_variance.csv`, figure `02_single_split_variance.png`).
5. **Integration.** `engine.py` imports the predictor but never calls it; `recommender.py` is imported by nothing;
   `app.py` used `pd` without importing it (silently swallowed). Pickles need scikit-learn 1.6.0 while
   `requirements.txt` said `>=1.3`.

## Phase 2 — Baselines  (`02_baselines.py`)

Leave-one-paper-out (LOGO), 8 original features, measured rows only, MAE in log10 units:

| Model | OTR (44 rows / 15 papers) | WVTR (71 / 16) |
|---|---|---|
| Dummy mean | 1.54 | 1.53 |
| Dummy median | 1.48 | 1.28 |
| Linear regression | 58.3 (unstable) | **0.74** |
| Ridge | 1.87 | 0.85 |
| Lasso | 1.48 | 0.86 |
| Random Forest | 1.69 | 1.10 |
| Extra Trees | 1.66 | 1.04 |
| Gradient Boosting | 1.71 | 0.95 |

* OTR: **nothing beats the mean predictor** (bootstrap CIs of skill all include 0 or are negative).
* WVTR: regularised/linear models clearly beat the baseline (skill 0.44–0.52, CI excludes 0); the original Random
  Forest is the *weak* choice (skill 0.28).

## Phase 3 — Dataset limitations  (`03_dataset_limitations.py`)

* **Tiny and clustered.** OTR: 44 measured rows / 15 papers (97 incl. estimated / 23 papers). WVTR: 71 / 16 (117 / 19).
  One paper supplies up to 17 of 71 WVTR rows.
* **Source dominates the target.** 81 % (OTR) and 94 % (WVTR) of target variance is *between papers*;
  `base_material` alone explains 64 % / 76 % because it is parsed from the paper title (`data_cleaning.ipynb` cell 20).
  Coarse material class explains 21 % / 62 % — which is why WVTR is learnable and OTR is not.
* **Most targets are converted, not measured.** In `semi-processed_2.csv` WVTR is reported directly in 10 rows and as a
  permeability coefficient in 134 (93 % derived); OTR 21 vs 102 (83 %). The flag `*_is_estimated` coincides exactly with
  `thickness_is_assumed` (all 53 estimated OTR rows have the default 100 µm).
* **Unit physics.** WVP→WVTR multiplies by 101,325 Pa. Water-vapour driving force is a vapour-pressure difference
  (≈ 3.2 kPa at 25 °C), ~30× smaller (≈ 1.5 log10). Derived rows have median 2.2 × 10⁴ g/m²/day vs 0.37 for the 10 directly
  reported rows (`results/03_wvtr_unit_check.csv`; different materials, so this is supporting evidence, the physics argument
  is the main one). **Treat WVTR numbers as relative, not absolute.**
* **Other issues.** 51 % missing secondary material; 44 % assumed thickness; 17 % of rows are exactly 23 °C / 50 % RH
  (likely default-imputed); OTR×WVTR cartesian pairing duplicated measurements (83 rows in repeat groups).
  Provenance flags (`is_native_standard`, `thickness_is_assumed`) are not knowable for a new material.

## Phase 4 — Feature engineering  (`04_feature_engineering.py`)

Six feature sets × (direct vs thickness-normalised target) × 5 models, LOGO.

* Thickness-normalised target: learn `log10 P = log10 TR + log10 l`, convert back with the row's thickness
  (exact for permeability-derived rows). A **physics-only** predictor (mean log10 P, no ML) is the honest baseline.
* **OTR:** physics-only 1.35 < best ML 1.40 (RF, normalised). ML adds nothing.
* **WVTR:** physics-only 1.08; best direct Ridge on `no_flags` 0.79; Ridge on `class_env` 0.82. Trees stay 0.9–1.3.
  Gains from "material class + hydrophilicity × RH + 1/T" are modest and within noise of the simpler variants.
* **Choice:** Ridge + `class_env` — fewer paper-identifying features, no provenance flags, interpretable —
  chosen *over* the nominally best `no_flags` (0.79) because the gap is far inside the uncertainty. Declared before Phase 5.

## Phase 5 — Rigorous validation  (`05_rigorous_validation.py`, `tests/`)

**A. How wrong is row-level CV?** (MAE / R²)

| Config | random 5-fold | grouped 5-fold | leave-paper-out | leave-material-out |
|---|---|---|---|---|
| WVTR deployed-style RF | 0.63 / 0.68 | 1.11 / 0.11 | 1.11 / 0.14 | 1.18 / −0.03 |
| WVTR Ridge class_env | 0.46 / 0.83 | 0.87 / 0.52 | 0.82 / 0.56 | 0.74 / 0.64 |
| OTR deployed-style RF | 1.45 / −0.01 | 1.68 / −0.29 | 1.77 / −0.40 | 1.72 / −0.22 |

Random CV makes the WVTR forest look like R² 0.68; the paper-held-out truth is 0.14. This is the leakage story.

**B. Nested CV** (model/feature choice made inside each training set, 38 candidates, 15–16 outer folds):

| | MAE | R² | skill vs mean | 95 % CI (paper bootstrap) |
|---|---|---|---|---|
| WVTR | **1.02** | 0.27 | +0.33 | [0.02, 0.55] |
| OTR | 1.73 | −0.61 | −0.12 | [−0.46, 0.17] |

The selected WVTR config's own LOGO MAE (0.82) is optimistic by ≈ 0.2 due to selection; **quote 1.0 as the honest figure.**
Ridge/class_env was picked in 12 of 16 outer folds, so the choice is stable.

**C. Uncertainty.** Calibrating on other papers only, WVTR 80 % interval = ±1.60 log10 (×40 each way), empirical
coverage 0.79; OTR baseline ±1.96 log10. These are the numbers a user should see.

**D. Decisions.** For the thresholds used by `recommender.py`, the models cannot find passing materials:
WVTR ≤ 10 g/m²/day has 8 true passes of 71 and the model predicts none (recall 0); OTR ≤ 10 has 15 of 44, model flags 7 with precision 0.

**Integrity tests** (`tests/test_validation_integrity.py`): grouped schemes never share a paper; held-out labels cannot
influence their own predictions; scaler statistics equal training-row statistics; random CV *does* share papers.

## Phase 6 — Finalised deliverables

* `models/v2/wvtr_ridge_v2.json`: Ridge on 71 rows, transparent coefficients, no pickle, reproduces the sklearn pipeline to 1e-9 (tested).
* `models/v2/otr_baseline_v2.json`: physics-only baseline, labelled `baseline_only`.
* `ml/predictor_v2.py`: returns value + 80 % interval + warnings (unknown material, out-of-range inputs).
* Learning curve (`06_wvtr_learning_curve.png`): MAE falls from 1.60 (3 training papers) to 0.95 (13) and has not flattened —
  the main lever is **more papers**, not a fancier model.
* Per-paper errors (`06_wvtr_error_per_paper.png`): the model beats the mean predictor on 10 of 16 held-out papers, ties on 1 and
  loses on 5 — report this when presenting.
* Coefficients (`06_wvtr_coefficients.png`) are for explanation only: temperature and 1/T are collinear.

## Limitations of this study

* Only 15–16 independent papers; every CI is wide and a different set of papers could move conclusions.
* Feature-set/model choices in Phase 4 were made on the same LOGO folds; Phase 5B quantifies but cannot remove this.
* The WVTR ΔP correction was **diagnosed, not applied**: rows cannot be separated into direct vs derived inside the
  committed 171-row table. Re-deriving targets from `semi-processed_2.csv` with correct physics is the highest-value next step.
* The master-table construction script that produced `packaging_materials_db.csv` is not in the repo
  (notebook state only), so the table is treated as a given.
