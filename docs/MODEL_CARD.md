# Model card — SafeStore barrier estimators v2

**Intended use:** order-of-magnitude screening of film barrier properties for research/education. **Not for** commercial
spec sign-off, regulatory claims, multilayer laminates, or ranking materials whose WVTR differs by < 1 order of magnitude.

## WVTR model (`models/v2/wvtr_ridge_v2.json`)
* Ridge (α = 3) on standardised features: material class (6 + other), material type, secondary-additive class,
  log10 thickness, temperature, RH, hydrophilic flag, hydrophilic × RH, 1000/T, synthetic flag.
* Data: 71 measured rows, 16 papers (`data/packaging_materials_db.csv`, rows not flagged estimated).
* Validation: leave-one-paper-out MAE 0.82 (selection-optimistic); **nested CV MAE 1.02 log10, R² 0.27, skill vs mean +0.33 (95 % CI 0.02–0.55)**.
* Uncertainty: 80 % interval ±1.60 log10 (empirical leave-paper-out coverage 0.79); 50 % ±0.52; 90 % ±2.03.
* Known failures: cannot flag low-WVTR (≤ 10 g/m²/day) materials (recall 0 of 8); worse than the mean predictor on 5 of 16 held-out papers.
* Caveat: training targets are mostly permeability coefficients converted with a 1 atm ΔP — **absolute values are likely inflated ~30×; use relatively.**

## OTR estimate (`models/v2/otr_baseline_v2.json`)
Physics-only baseline `OTR = 10^3.41 / thickness_µm` cm³/m²/day with ±1.96 log10 (80 %) interval. Same answer for every material.
No ML model beat it (nested ML MAE 1.73 vs mean predictor 1.54).

## Ethical / safety note
Wrong packaging advice can cause food spoilage. The interval and `status` fields exist so they cannot be dropped silently.

## Reproduce
`bash run_all_experiments.sh` then `pytest -q`.
