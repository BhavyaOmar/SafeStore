# What is science, what is a heuristic, what is ML?

Say this plainly in an interview: **the web app's recommendation engine contains no ML and no validated scientific model.**

| Component | File | Class | Evidence level |
|---|---|---|---|
| Transmission rate from permeability, `TR = P/l` | `data_cleaning.ipynb`, `ml/predictor_v2.py` (thickness normalisation) | **Scientific calculation** (Fick's law, homogeneous film) | Textbook; invalid for multilayer/coated films. WVTR conversion in the notebook used the wrong pressure difference. |
| Max OTR / WVTR requirement | `engine.calculate_barrier_requirements` | **Rule-based heuristic** | Hand-chosen bands from moisture, fat, respiration, shelf life. No cited source per threshold; not validated. |
| Catalog OTR / WVTR / thickness / puncture / sealability | `ml/materials_catalog.py` | **Lookup (hand-entered)** | Test conditions and sources not cited in repo. |
| Barrier / mechanical / seal / sustainability scores, ranking | `engine.evaluate_material` | **Rule-based heuristic** | Weights 45/20/15/20 are arbitrary. |
| Shelf-life | `engine.predict_shelf_life` | **Rule-based heuristic** | Name says "predict" and docstring said "kinetics"; it is `target_days × min(1.8, allowed/catalog barrier)`. Not validated. |
| MAP gas mixes | `engine` + `ml/food_commodities.py` | **Lookup** | Literature-informed, unverified. |
| WVTR regression | `ml/predictor_v2.py` | **ML prediction** | Nested paper-held-out MAE ≈ 1.0 log10; not wired into the app. |
| OTR estimate | `ml/predictor_v2.py` | **Physics baseline (not ML)** | Beat every ML model tried. |
| v1 Random Forests | `ml/predictor.py`, `ml/recommender.py` | **Legacy ML** | Never validated on unseen papers; not wired into the app. |

## Relationship between modules

```
app.py ──► ml/engine.py ──► ml/materials_catalog.py, ml/food_commodities.py     (rule-based; the live product)

ml/predictor_v2.py  (JSON models, honest intervals)    ← not called by the app yet
ml/predictor.py ◄── ml/recommender.py  (v1 pickles, legacy prototype)           ← not called by the app
```
The ML side models **academic bio-films/coatings**; the engine ranks **commercial laminates**. They only meet if the catalog
is mapped to the dataset's material classes — future work, and only meaningful once the data covers laminates.

## Suggested wording for the UI / pitch
"A rule-based decision-support tool built on literature-informed reference values, with an experimental ML component that
estimates water-vapour barrier to within about an order of magnitude. It is a screening aid, not a replacement for barrier or shelf-life testing."
