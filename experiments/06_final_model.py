"""
Phase 6 - finalise: fit the defensible models, export them as transparent JSON, make the figures
and a learning curve, and verify that the JSON predictor reproduces the sklearn pipeline exactly.

Shipped artefacts (models/v2/):
  wvtr_ridge_v2.json   Ridge regression (a=3) on 'class_env' features, trained on measured WVTR rows.
                       Experimental: coarse (order-of-magnitude) estimate with an explicit 80% interval.
  otr_baseline_v2.json Physics-only baseline  log10 OTR = mean log10(P) - log10(thickness).
                       NOT a machine-learning model: no ML configuration beat it under paper-held-out validation.
"""
import json
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import (ROOT, RESULTS, FIGS, SEED, get_task, make_pipeline, ThicknessNormalised, cv_predict, metrics,
                    MATERIAL_CLASS)

OUT = ROOT / "models" / "v2"
OUT.mkdir(parents=True, exist_ok=True)

# =========================================================================== WVTR
X, y, g = get_task("WVTR", True)
est = make_pipeline("Ridge (a=3)", "class_env")
loo = cv_predict(est, X, y, g, "LOGO-doc")[0]
base = cv_predict(make_pipeline("Dummy (mean)", "original"), X, y, g, "LOGO-doc")[0]
phys = cv_predict(ThicknessNormalised(make_pipeline("Dummy (mean)", "logthick")), X, y, g, "LOGO-doc")[0]
res = np.abs(y - loo)
half = {str(a): float(np.quantile(res, a)) for a in (0.5, 0.8, 0.9)}
m = metrics(y, loo)

pd.DataFrame(dict(paper_index=pd.factorize(g)[0] + 1, base_material=X.base_material,
                  material_class=X.base_material.map(MATERIAL_CLASS), thickness_um=X.thickness_um,
                  RH_pct=X.RH_pct, y_true_log10=y, y_loo_pred_log10=loo, abs_err=res)).to_csv(
    RESULTS / "06_wvtr_loo_predictions.csv", index=False)

final = make_pipeline("Ridge (a=3)", "class_env").fit(X, y)
ct = final.named_steps["prep"].ct_
cat_cols, num_cols = list(ct.transformers_[0][2]), list(ct.transformers_[1][2])
oh = ct.named_transformers_["cat"].named_steps["oh"]
imp = ct.named_transformers_["num"].named_steps["imp"]
sc = ct.named_transformers_["num"].named_steps["sc"]
model = final.named_steps["model"]
names = list(ct.get_feature_names_out())
spec = dict(
    schema_version=1, target="WVTR", unit="g/(m2 day)", prediction_scale="log10", feature_level="class_env",
    cat_cols=cat_cols, categories={c: [str(v) for v in cats] for c, cats in zip(cat_cols, oh.categories_)},
    num_cols=num_cols, num_impute=imp.statistics_.tolist(), num_mean=sc.mean_.tolist(), num_scale=sc.scale_.tolist(),
    coef=model.coef_.tolist(), intercept=float(model.intercept_), feature_names=names,
    interval_half_width_log10=half,
    training=dict(n_rows=int(len(y)), n_papers=int(len(np.unique(g))), sklearn_version=sklearn.__version__,
                  target_rows="measured only (OTR/WVTR flagged estimated are excluded)"),
    validation=dict(LOGO_MAE_log10=m["MAE"], LOGO_RMSE_log10=m["RMSE"], LOGO_R2=m["R2"],
                    LOGO_within_1_log10=m["within_1log"], mean_predictor_LOGO_MAE=metrics(y, base)["MAE"],
                    physics_only_LOGO_MAE=metrics(y, phys)["MAE"],
                    note="LOGO numbers for this configuration are selection-optimistic; the honest estimate of the "
                         "select-then-fit procedure is the nested-CV MAE in results/05_nested_cv_WVTR.csv"),
    status="experimental", supported_material_classes=sorted(set(MATERIAL_CLASS.values())),
    domain=dict(thickness_um=[float(X.thickness_um.min()), float(X.thickness_um.max())],
                temperature_C=[float(X.temperature_C.min()), float(X.temperature_C.max())],
                RH_pct=[float(X.RH_pct.min()), float(X.RH_pct.max())]),
)
(OUT / "wvtr_ridge_v2.json").write_text(json.dumps(spec, indent=2))
coef = pd.DataFrame(dict(feature=names, coefficient=model.coef_)).sort_values("coefficient", key=abs, ascending=False)
coef.to_csv(RESULTS / "06_wvtr_ridge_coefficients.csv", index=False)
np.save(RESULTS / "_wvtr_sklearn_pred_check.npy", final.predict(X))   # used by tests/test_predictor_v2.py

# =========================================================================== OTR (baseline only)
Xo, yo, go = get_task("OTR", True)
base_o = cv_predict(make_pipeline("Dummy (mean)", "original"), Xo, yo, go, "LOGO-doc")[0]
phys_o = cv_predict(ThicknessNormalised(make_pipeline("Dummy (mean)", "logthick")), Xo, yo, go, "LOGO-doc")[0]
rf_o = cv_predict(ThicknessNormalised(make_pipeline("Random Forest", "logthick")), Xo, yo, go, "LOGO-doc")[0]
logP = yo + np.log10(Xo.thickness_um.to_numpy(float))
res_o = np.abs(yo - phys_o)
otr_spec = dict(
    schema_version=1, target="OTR", unit="cm3/(m2 day)", prediction_scale="log10", model_type="physics_only_baseline",
    formula="log10(OTR) = mean_log10_P - log10(thickness_um)", mean_log10_P=float(logP.mean()),
    interval_half_width_log10={str(a): float(np.quantile(res_o, a)) for a in (0.5, 0.8, 0.9)},
    training=dict(n_rows=int(len(yo)), n_papers=int(len(np.unique(go)))),
    validation=dict(physics_only_LOGO_MAE=metrics(yo, phys_o)["MAE"], mean_predictor_LOGO_MAE=metrics(yo, base_o)["MAE"],
                    best_ML_LOGO_MAE=metrics(yo, rf_o)["MAE"],
                    note="No machine-learning configuration beat the physics-only baseline under paper-held-out validation "
                         "(see results/04_* and 05_nested_cv_OTR.csv). Treat as an order-of-magnitude prior, not a prediction for a specific material."),
    status="baseline_only",
)
(OUT / "otr_baseline_v2.json").write_text(json.dumps(otr_spec, indent=2))

# =========================================================================== figures
cls = X.base_material.map(MATERIAL_CLASS).fillna("other")
palette = dict(zip(sorted(cls.unique()), plt.cm.tab10.colors))
fig, ax = plt.subplots(figsize=(5.8, 5.4))
for c in sorted(cls.unique()):
    k = (cls == c).to_numpy()
    ax.scatter(y[k], loo[k], s=38, color=palette[c], edgecolor="k", lw=.3, label=f"{c} (n={k.sum()})")
lo, hi = min(y.min(), loo.min()) - .3, max(y.max(), loo.max()) + .3
ax.plot([lo, hi], [lo, hi], "k-", lw=1)
ax.fill_between([lo, hi], [lo - half["0.8"], hi - half["0.8"]], [lo + half["0.8"], hi + half["0.8"]], color="gray", alpha=.15,
                label=f"80% interval (+/-{half['0.8']:.2f} log10)")
ax.set_xlabel("measured log10 WVTR"); ax.set_ylabel("leave-one-paper-out prediction")
ax.set_title(f"WVTR: held-out-paper predictions\nMAE={m['MAE']:.2f}, R2={m['R2']:.2f} (selection-optimistic)")
ax.legend(fontsize=7, loc="upper left"); plt.tight_layout(); plt.savefig(FIGS / "06_wvtr_pred_vs_actual.png", dpi=150); plt.close()

pp = pd.DataFrame(dict(paper=pd.factorize(g)[0] + 1, err=res, base_err=np.abs(y - base), n=1)).groupby("paper").agg(
    model_MAE=("err", "mean"), mean_pred_MAE=("base_err", "mean"), rows=("n", "sum"))
fig, ax = plt.subplots(figsize=(8, 3.8)); xx = np.arange(len(pp)); w = .4
ax.bar(xx - w / 2, pp.mean_pred_MAE, w, label="mean predictor", color="#999")
ax.bar(xx + w / 2, pp.model_MAE, w, label="Ridge / class_env", color="#2a6fbb")
ax.set_xticks(xx); ax.set_xticklabels([f"P{i}\n(n={r})" for i, r in zip(pp.index, pp.rows)], fontsize=7)
ax.set_ylabel("MAE (log10)"); ax.set_title("WVTR: error on each held-out paper"); ax.legend()
plt.tight_layout(); plt.savefig(FIGS / "06_wvtr_error_per_paper.png", dpi=150); plt.close()
pp.to_csv(RESULTS / "06_wvtr_error_per_paper.csv")

fig, ax = plt.subplots(figsize=(6, 4.4)); cf = coef.head(12).iloc[::-1]
ax.barh(cf.feature.str.replace("cat__", "").str.replace("num__", ""), cf.coefficient,
        color=["#d95f02" if v < 0 else "#2a6fbb" for v in cf.coefficient])
ax.set_title("WVTR Ridge: largest standardised coefficients"); plt.tight_layout()
plt.savefig(FIGS / "06_wvtr_coefficients.png", dpi=150); plt.close()

# learning curve (random subsets of training papers, evaluated on all remaining papers)
rows = []
uniq = np.unique(g)
for k in (3, 5, 7, 9, 11, 13):
    for rep in range(60):
        rng = np.random.RandomState(SEED + rep)
        tr_docs = rng.choice(uniq, k, replace=False)
        tr = np.isin(g, tr_docs)
        mod = make_pipeline("Ridge (a=3)", "class_env").fit(X[tr], y[tr])
        dm = make_pipeline("Dummy (mean)", "original").fit(X[tr], y[tr])
        rows.append(dict(k=k, model=np.mean(np.abs(y[~tr] - mod.predict(X[~tr]))),
                         baseline=np.mean(np.abs(y[~tr] - dm.predict(X[~tr])))))
lc = pd.DataFrame(rows).groupby("k").agg(["mean", "std"]); lc.columns = ["_".join(c) for c in lc.columns]
lc.to_csv(RESULTS / "06_wvtr_learning_curve.csv")
fig, ax = plt.subplots(figsize=(5.6, 4))
for col, lab, c in (("model", "Ridge / class_env", "#2a6fbb"), ("baseline", "mean predictor", "#999")):
    ax.errorbar(lc.index, lc[f"{col}_mean"], lc[f"{col}_std"], marker="o", label=lab, color=c, capsize=3)
ax.set_xlabel("number of training papers"); ax.set_ylabel("MAE on unseen papers (log10)")
ax.set_title("WVTR learning curve: more papers still help"); ax.legend(); plt.tight_layout()
plt.savefig(FIGS / "06_wvtr_learning_curve.png", dpi=150); plt.close()

# OTR: three-way bar
fig, ax = plt.subplots(figsize=(5.4, 3.6))
vals = [metrics(yo, base_o)["MAE"], metrics(yo, phys_o)["MAE"], metrics(yo, rf_o)["MAE"]]
ax.bar(["mean\npredictor", "physics-only\n(P/thickness)", "best ML\n(RF, norm.)"], vals, color=["#999", "#1b9e77", "#2a6fbb"])
for i, v in enumerate(vals):
    ax.text(i, v + .02, f"{v:.2f}", ha="center")
ax.set_ylabel("LOGO MAE (log10)"); ax.set_title("OTR: ML does not beat the physics-only baseline")
plt.tight_layout(); plt.savefig(FIGS / "06_otr_baselines.png", dpi=150); plt.close()

print("WVTR LOGO:", {k: round(v, 3) for k, v in m.items()}, "| interval half-widths:", {k: round(v, 2) for k, v in half.items()})
print(lc.round(3).to_string())
print(pp.round(2).to_string())
print(coef.head(10).round(3).to_string(index=False))
print("OTR LOGO MAE  mean/physics/RF:", [round(v, 3) for v in vals], "| mean log10 P:", round(float(logP.mean()), 2))
