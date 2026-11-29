# Experiments
Run in order (or `bash ../run_all_experiments.sh`). Seeds are fixed (`common.SEED = 42`).

| Script | Phase | Output |
|---|---|---|
| `01_pipeline_audit.py`, `01b_audit_deployed_models.py` (legacy env) | 1 audit | `results/audit_*` |
| `02_baselines.py` | 2 baselines | `results/02_*` |
| `03_dataset_limitations.py` | 3 data | `results/03_*` |
| `04_feature_engineering.py OTR|WVTR` | 4 features | `results/04_*` |
| `05_rigorous_validation.py OTR|WVTR` | 5 validation | `results/05_*` |
| `06_final_model.py` | 6 final | `models/v2/`, `results/06_*`, figures |

`common.py` holds the pipelines and validation schemes; row-wise features live in `ml/features.py`.
Rule: every fitted step sits inside an sklearn `Pipeline`; whole papers are held out.
