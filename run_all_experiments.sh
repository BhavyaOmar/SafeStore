#!/usr/bin/env bash
# Reproduces every number in reports/INVESTIGATION_REPORT.md (about 10 minutes on 1 CPU).
set -euo pipefail
PY=${PYTHON:-python3}
cd "$(dirname "$0")/experiments"
$PY 01_pipeline_audit.py
$PY 02_baselines.py
$PY 03_dataset_limitations.py
$PY 04_feature_engineering.py OTR
$PY 04_feature_engineering.py WVTR
$PY 05_rigorous_validation.py WVTR
$PY 05_rigorous_validation.py OTR
$PY 06_final_model.py
cd ..
$PY -m pytest -q tests
echo "Optional (needs scikit-learn==1.6.0, see requirements-legacy.txt): python experiments/01b_audit_deployed_models.py"
