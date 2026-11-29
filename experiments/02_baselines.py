"""
Phase 2 - proper baselines.

(a) Compare Dummy / Linear / Ridge / Lasso / RF / ExtraTrees / GB on the ORIGINAL 8 features
    under leave-one-paper-out (LOGO-doc) validation, on measured targets and on all targets.
(b) Re-run the notebook's own protocol (single 80/20 GroupShuffleSplit, all rows, RandomForest)
    with 200 different seeds to show how much one split can swing.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from common import (MODELS, RESULTS, FIGS, SEED, get_task, make_estimator, cv_predict,
                    metrics, cluster_bootstrap, make_pipeline)

rows, store = [], {}
for tname in ("OTR", "WVTR"):
    for measured_only in (True, False):
        X, y, g = get_task(tname, measured_only)
        base_p = None
        for mname in MODELS:
            est = make_estimator(mname, "original")
            p = cv_predict(est, X, y, g, "LOGO-doc")[0]
            if mname == "Dummy (mean)":
                base_p = p
            m = metrics(y, p)
            ci = cluster_bootstrap(y, p, base_p, g, n_boot=1000) if mname != "Dummy (mean)" else dict(MAE_CI=(np.nan,)*2, skill_CI=(np.nan,)*2, P_skill_gt0=np.nan)
            rows.append(dict(target=tname, targets_used="measured only" if measured_only else "measured+estimated",
                             n_rows=len(y), n_papers=len(np.unique(g)), model=mname, **m,
                             MAE_skill_vs_mean=1 - m["MAE"] / metrics(y, base_p)["MAE"],
                             skill_CI_lo=ci["skill_CI"][0], skill_CI_hi=ci["skill_CI"][1],
                             P_beats_mean=ci["P_skill_gt0"]))
            store[(tname, measured_only, mname)] = p
res = pd.DataFrame(rows)
res.to_csv(RESULTS / "02_baselines_logo.csv", index=False)
pd.set_option("display.width", 220)
for (t, mo), d in res.groupby(["target", "targets_used"]):
    print(f"\n=== {t} | {mo} | n={d.n_rows.iloc[0]} rows, {d.n_papers.iloc[0]} papers | LOGO-doc")
    print(d[["model", "MAE", "RMSE", "R2", "Spearman", "within_1log", "MAE_skill_vs_mean", "skill_CI_lo", "skill_CI_hi"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, t in zip(axes, ("OTR", "WVTR")):
    d = res[(res.target == t) & (res.targets_used == "measured only")]
    cols = ["#999999" if m.startswith("Dummy") else "#2a6fbb" for m in d.model]
    ax.barh(d.model, d.MAE, color=cols)
    ax.axvline(d[d.model == "Dummy (mean)"].MAE.iloc[0], color="k", ls="--", lw=1)
    ax.set_title(f"{t}: leave-one-paper-out MAE (log10), measured rows")
    ax.invert_yaxis(); ax.set_xlabel("MAE (log10 units) - lower is better")
plt.tight_layout(); plt.savefig(FIGS / "02_baselines_mae.png", dpi=140); plt.close()

# ---------------------------------------------------------------- (b) original protocol, many seeds
feats_df = {}
vrows = []
for tname in ("OTR", "WVTR"):
    X, y, g = get_task(tname, measured_only=False)       # original protocol used all rows
    est_col = "OTR_is_estimated" if tname == "OTR" else "WVTR_is_estimated"
    for seed in range(200):
        tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, groups=g))
        pipe = make_pipeline("Random Forest", "original")
        pipe.set_params(model__n_estimators=100)
        pipe.fit(X.iloc[tr], y[tr])
        pm = pipe.predict(X.iloc[te])
        mdum = make_pipeline("Dummy (mean)", "original").fit(X.iloc[tr], y[tr])
        pd_ = mdum.predict(X.iloc[te])
        m, b = metrics(y[te], pm), metrics(y[te], pd_)
        vrows.append(dict(target=tname, seed=seed, n_test=len(te), test_papers=len(np.unique(g[te])),
                          est_share=float(X.iloc[te][est_col].mean()), RF_MAE=m["MAE"], RF_R2=m["R2"],
                          Dummy_MAE=b["MAE"], Dummy_R2=b["R2"], RF_beats_dummy=m["MAE"] < b["MAE"]))
v = pd.DataFrame(vrows); v.to_csv(RESULTS / "02_original_split_variance.csv", index=False)
print("\n=== Original protocol (single 80/20 grouped split, all rows, RF) repeated over 200 seeds")
print(v.groupby("target").agg(RF_R2_median=("RF_R2", "median"), RF_R2_p10=("RF_R2", lambda s: s.quantile(.1)),
                              RF_R2_p90=("RF_R2", lambda s: s.quantile(.9)), RF_MAE_median=("RF_MAE", "median"),
                              Dummy_MAE_median=("Dummy_MAE", "median"),
                              share_RF_beats_dummy=("RF_beats_dummy", "mean")).round(3).to_string())
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, t in zip(axes, ("OTR", "WVTR")):
    s = v[v.target == t]
    ax.hist(s.RF_R2.clip(-6, 1), bins=30, color="#2a6fbb")
    ax.axvline(0, color="k", ls="--"); ax.set_title(f"{t}: test R2 across 200 random group splits (clipped at -6)")
    ax.set_xlabel("R2 on held-out papers")
plt.tight_layout(); plt.savefig(FIGS / "02_single_split_variance.png", dpi=140); plt.close()
