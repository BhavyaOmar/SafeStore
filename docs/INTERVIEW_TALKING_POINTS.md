# Presenting SafeStore to an interviewer

## 1. 60-second story
"I inherited a hackathon project with an ML component whose metrics were negative. Instead of tuning until it looked good, I audited it.
I found the evaluation didn't describe the deployed models, the 'materials' were really paper identifiers, most targets were converted
permeability values with a wrong pressure term for water vapour, and the web app never called the model. I rebuilt the evaluation with
paper-held-out and nested CV: row-level CV said R² 0.68, honest R² was 0.14–0.27. OTR turned out unpredictable from this data — a physics
baseline beats every model — while WVTR is predictable to about an order of magnitude with a simple Ridge. I shipped that, with intervals, tests and a model card."

## 2. Defensible claims
* WVTR: nested paper-held-out MAE ≈ 1.0 log10 (R² ≈ 0.27), significantly better than a mean predictor (CI 0.02–0.55).
* Random-split validation inflated WVTR R² from ~0.14 to ~0.68 on this dataset.
* No ML model beat a physics baseline for OTR with 44 rows / 15 papers.
* The app's recommendations are rule-based heuristics; ML is experimental and separate.

## 3. Do NOT claim
"Accurate/validated AI recommendations", "predicts OTR", "validated with TRANSMAT", "shelf-life kinetics", R² from random splits,
or anything about laminates (PET/Alu/PE).

## 4. Likely questions
* *Why Ridge over Random Forest?* 71 rows, collinear features, extrapolation across papers; trees can't extrapolate and memorise paper-specific categories. Measured, not assumed (MAE 0.82 vs 1.10).
* *Why leave-one-paper-out?* Rows from one paper share lab, protocol, unit path; 81–94 % of variance is between papers.
* *Isn't picking the best of 38 configs overfitting?* Yes — that is why I report nested CV (1.02) rather than the selected config's LOGO (0.82).
* *What would you do next?* Re-derive targets from `semi-processed_2.csv` with correct ΔP, add direct-measurement data (e.g. lab/ASTM datasheets for commercial films), map engine catalog to model classes, then re-evaluate.
* *Why is OTR unpredictable?* Only 21 % of its variance is explained by material class; the rest is paper-specific and 83 % of values are conversions with assumed thickness.
