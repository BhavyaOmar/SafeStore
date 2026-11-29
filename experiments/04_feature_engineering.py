"""
Phase 4 - feature engineering ablation (leave-one-paper-out, measured targets).

Axes
  level      : original -> no_flags -> logthick -> class -> class_env -> class_env_base
  normalise  : learn log10(TR) directly, or learn log10(P)=log10(TR)+log10(thickness) and divide it back out
  model      : Ridge, Lasso, Random Forest, Extra Trees, Gradient Boosting (Huber)
Baselines are computed in the SAME folds: plain mean predictor, and a 'physics-only' predictor
(mean log10 P, converted with the row's thickness) which uses no ML features at all.
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from common import (RESULTS, FIGS, FEATURE_LEVELS, get_task, make_pipeline, ThicknessNormalised,
                    cv_predict, metrics, cluster_bootstrap)

MODELS_P4 = ["Ridge (a=3)", "Lasso (a=0.1)", "Random Forest", "Extra Trees", "GB (Huber loss)"]
rows = []
TARGET_LIST = sys.argv[1:] or ["OTR", "WVTR"]
for tname in TARGET_LIST:
    X, y, g = get_task(tname, True)
    plain = cv_predict(make_pipeline("Dummy (mean)", "original"), X, y, g)[0]
    physics = cv_predict(ThicknessNormalised(make_pipeline("Dummy (mean)", "logthick")), X, y, g)[0]
    mae_plain = metrics(y, plain)["MAE"]
    for lab, p in (("Dummy (mean)", plain), ("Physics-only: mean log10 P / thickness", physics)):
        m = metrics(y, p)
        rows.append(dict(target=tname, level="-", normalise=lab.startswith("Physics"), model=lab, **m,
                         skill_vs_plain_mean=1 - m["MAE"] / mae_plain, skill_CI_lo=np.nan, skill_CI_hi=np.nan))
    for level in FEATURE_LEVELS:
        for normalise in (False, True):
            for mname in MODELS_P4:
                pipe = make_pipeline(mname, level)
                if "n_estimators" in pipe.named_steps["model"].get_params():
                    pipe.set_params(model__n_estimators=100)
                est = ThicknessNormalised(pipe) if normalise else pipe
                p = cv_predict(est, X, y, g)[0]
                m = metrics(y, p)
                ci = cluster_bootstrap(y, p, plain, g, n_boot=500)
                rows.append(dict(target=tname, level=level, normalise=normalise, model=mname, **m,
                                 skill_vs_plain_mean=1 - m["MAE"] / mae_plain,
                                 skill_CI_lo=ci["skill_CI"][0], skill_CI_hi=ci["skill_CI"][1]))
        print(tname, level, "done", file=sys.stderr, flush=True)
R = pd.DataFrame(rows)
tag = "_".join(TARGET_LIST) if sys.argv[1:] else "all"
R.to_csv(RESULTS / f"04_feature_engineering_logo_{tag}.csv", index=False)
pd.set_option("display.width", 230)
for t in TARGET_LIST:
    d = R[R.target == t]
    print(f"\n=== {t}: baselines"); print(d[d.level == "-"][["model", "MAE", "RMSE", "R2", "within_1log"]].round(3).to_string(index=False))
    best = d[d.level != "-"].sort_values("MAE").head(12)
    print(f"--- {t}: top 12 configs by LOGO MAE")
    print(best[["level", "normalise", "model", "MAE", "RMSE", "R2", "within_1log", "skill_vs_plain_mean", "skill_CI_lo", "skill_CI_hi"]].round(3).to_string(index=False))
    pv = d[d.level != "-"].pivot_table(index=["level", "normalise"], columns="model", values="MAE").round(3)
    print(f"--- {t}: MAE table"); print(pv.to_string())

# heatmap: best-model MAE per (level, normalise)
fig, axes = plt.subplots(1, len(TARGET_LIST), figsize=(6 * len(TARGET_LIST), 4), squeeze=False)
for ax, t in zip(axes[0], TARGET_LIST):
    d = R[(R.target == t) & (R.level != "-")]
    piv = d.groupby(["level", "normalise"]).MAE.min().unstack()
    piv = piv.reindex(FEATURE_LEVELS)
    base = R[(R.target == t) & (R.model == "Dummy (mean)")].MAE.iloc[0]
    x = np.arange(len(piv)); w = .38
    ax.bar(x - w / 2, piv[False], w, label="direct log10 TR", color="#2a6fbb")
    ax.bar(x + w / 2, piv[True], w, label="thickness-normalised", color="#1b9e77")
    ax.axhline(base, color="k", ls="--", lw=1, label="mean-predictor baseline")
    ax.set_xticks(x); ax.set_xticklabels(piv.index, rotation=25, ha="right")
    ax.set_title(f"{t}: best-model LOGO MAE per feature set"); ax.set_ylabel("MAE (log10)"); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIGS / f"04_feature_ablation_{tag}.png", dpi=140); plt.close()
