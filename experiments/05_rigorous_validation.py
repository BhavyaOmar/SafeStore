"""
Phase 5 - rigorous validation.

A. Same models, four validation schemes: random 5-fold (rows), grouped 5-fold (papers),
   leave-one-paper-out, leave-one-material-out.   -> how optimistic is row-level CV?
B. Nested CV: the model/feature-set CHOICE itself is made inside each outer training set
   (inner grouped CV), so the reported score includes selection bias.
C. Uncertainty: leave-one-paper-out conformal-style interval half-widths and empirical coverage.
D. Decision-level check: does the model classify 'meets threshold' better than a trivial rule?
All preprocessing is inside sklearn Pipelines (see tests/test_validation_integrity.py).
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score
from common import (RESULTS, FIGS, get_task, make_pipeline, ThicknessNormalised, cv_predict, metrics,
                    cluster_bootstrap, SEED)
from sklearn.ensemble import RandomForestRegressor

TARGET_LIST = sys.argv[1:] or ["OTR", "WVTR"]


def build(mname, level, normalise, n_trees=100):
    pipe = make_pipeline(mname, level)
    if "n_estimators" in pipe.named_steps["model"].get_params():
        pipe.set_params(model__n_estimators=n_trees)
    return ThicknessNormalised(pipe) if normalise else pipe


def original_rf(tname):
    """The deployed model's exact hyper-parameters + original 8 features."""
    pipe = make_pipeline("Random Forest", "original")
    pipe.set_params(model__n_estimators=300, model__min_samples_leaf=6 if tname == "OTR" else 4)
    return pipe


# candidate pool for nested selection
CANDS = {"Dummy (mean)|original|False": (("Dummy (mean)", "original", False))}
CANDS["Physics-only|logthick|True"] = ("Dummy (mean)", "logthick", True)
for m in ["Ridge (a=3)", "Ridge (a=30)", "Lasso (a=0.1)", "GB (Huber loss)", "Random Forest", "Extra Trees"]:
    for lv in ["original", "logthick", "class_env"]:
        for nm in (False, True):
            CANDS[f"{m}|{lv}|{nm}"] = (m, lv, nm)

all_A, all_B, all_C, all_D = [], [], [], []
for tname in TARGET_LIST:
    X, y, g = get_task(tname, True)
    n_docs = len(np.unique(g))
    print(f"\n######## {tname}: {len(y)} rows / {n_docs} papers", flush=True)

    # ------------------------------------------------------------------ A
    # preferred final config per target (declared BEFORE this phase, from Phase 4 + domain reasoning)
    pref = {"OTR": ("Random Forest", "logthick", True), "WVTR": ("Ridge (a=3)", "class_env", False)}[tname]
    configs = {"Mean predictor": build("Dummy (mean)", "original", False),
               "Deployed-style RF (orig. features)": original_rf(tname),
               f"Phase-4 pick: {pref[0]} / {pref[1]} / norm={pref[2]}": build(*pref)}
    for scheme, reps in [("random-5fold", 10), ("group-5fold-doc", 10), ("LOGO-doc", 1), ("LOGO-material", 1)]:
        for cname, est in configs.items():
            sets = cv_predict(est, X, y, g, scheme, n_repeats=reps)
            m = {k: float(np.mean([metrics(y, p)[k] for p in sets])) for k in ("MAE", "RMSE", "R2", "within_1log")}
            all_A.append(dict(target=tname, scheme=scheme, config=cname, repeats=reps, **m))
    A = pd.DataFrame([r for r in all_A if r["target"] == tname])
    print(A.pivot_table(index="config", columns="scheme", values="MAE").round(3).to_string())
    print(A.pivot_table(index="config", columns="scheme", values="R2").round(3).to_string())

    # ------------------------------------------------------------------ B nested CV
    outer_pred, chosen, base_pred = np.zeros(len(y)), [], np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, groups=g):
        Xtr, ytr, gtr = X.iloc[tr].reset_index(drop=True), y[tr], g[tr]
        scores = {}
        for cname, (m, lv, nm) in CANDS.items():
            p = cv_predict(build(m, lv, nm, 60), Xtr, ytr, gtr, "group-5fold-doc")[0]
            scores[cname] = np.mean(np.abs(ytr - p))
        best = min(scores, key=scores.get)
        chosen.append(best)
        est = build(*CANDS[best]).fit(Xtr, ytr)
        outer_pred[te] = est.predict(X.iloc[te])
        base_pred[te] = build("Dummy (mean)", "original", False).fit(Xtr, ytr).predict(X.iloc[te])
        print("  outer fold ->", best, flush=True)
    mn, mb = metrics(y, outer_pred), metrics(y, base_pred)
    ci = cluster_bootstrap(y, outer_pred, base_pred, g, n_boot=2000)
    all_B.append(dict(target=tname, nested_MAE=mn["MAE"], nested_RMSE=mn["RMSE"], nested_R2=mn["R2"],
                      nested_within_1log=mn["within_1log"], baseline_MAE=mb["MAE"], baseline_R2=mb["R2"],
                      MAE_skill=1 - mn["MAE"] / mb["MAE"], skill_CI_lo=ci["skill_CI"][0], skill_CI_hi=ci["skill_CI"][1],
                      P_skill_gt0=ci["P_skill_gt0"], most_chosen=pd.Series(chosen).value_counts().index[0],
                      n_distinct_choices=len(set(chosen))))
    pd.Series(chosen).value_counts().rename("outer_folds_chosen").to_csv(RESULTS / f"05_nested_choices_{tname}.csv")
    print(pd.DataFrame(all_B[-1:]).T.to_string())

    # ------------------------------------------------------------------ C intervals (LOGO residuals of the preferred config)
    est = build(*pref)
    p = cv_predict(est, X, y, g, "LOGO-doc")[0]
    res = np.abs(y - p)
    cover = {}
    for alpha in (0.5, 0.8, 0.9):
        hw_all = np.quantile(res, alpha)
        cov = []
        for gi in np.unique(g):
            mask = g == gi
            hw = np.quantile(res[~mask], alpha)            # calibrate on the OTHER papers only
            cov.extend(res[mask] <= hw)
        cover[alpha] = (hw_all, float(np.mean(cov)))
        all_C.append(dict(target=tname, nominal=alpha, half_width_log10=hw_all, factor=10 ** hw_all,
                          empirical_coverage_leave_paper_out=cover[alpha][1]))
    print(pd.DataFrame([r for r in all_C if r["target"] == tname]).round(3).to_string(index=False))

    # ------------------------------------------------------------------ D decision-level
    thr = {"OTR": [("OTR <= 10 cm3/m2/day", 10.0), ("OTR <= 1 cm3/m2/day", 1.0)],
           "WVTR": [("WVTR <= 10 g/m2/day", 10.0), ("WVTR <= 5 g/m2/day", 5.0)]}[tname]
    base_p = cv_predict(build("Dummy (mean)", "original", False), X, y, g, "LOGO-doc")[0]
    for label, thv in thr:
        t = np.log10(thv)
        truth = y <= t
        pred = p <= t
        pb = base_p <= t
        n_pos = int(truth.sum())
        row = dict(target=tname, rule=label, n_rows=len(y), true_pass=n_pos,
                   model_pred_pass=int(pred.sum()), baseline_pred_pass=int(pb.sum()))
        if 0 < n_pos < len(y):
            row.update(model_bal_acc=balanced_accuracy_score(truth, pred), baseline_bal_acc=balanced_accuracy_score(truth, pb),
                       model_precision=float((truth & pred).sum() / max(pred.sum(), 1)) if pred.sum() else np.nan,
                       model_recall=float((truth & pred).sum() / n_pos))
        all_D.append(row)
    print(pd.DataFrame([r for r in all_D if r["target"] == tname]).round(3).to_string(index=False))

TAG = "_".join(TARGET_LIST)
A = pd.DataFrame(all_A); A.to_csv(RESULTS / f"05_validation_schemes_{TAG}.csv", index=False)
pd.DataFrame(all_B).to_csv(RESULTS / f"05_nested_cv_{TAG}.csv", index=False)
pd.DataFrame(all_C).to_csv(RESULTS / f"05_intervals_{TAG}.csv", index=False)
pd.DataFrame(all_D).to_csv(RESULTS / f"05_threshold_decisions_{TAG}.csv", index=False)

fig, axes = plt.subplots(1, len(TARGET_LIST), figsize=(6.2 * len(TARGET_LIST), 4), squeeze=False)
order = ["random-5fold", "group-5fold-doc", "LOGO-doc", "LOGO-material"]
for ax, t in zip(axes[0], TARGET_LIST):
    d = A[A.target == t]
    for cfg, dd in d.groupby("config"):
        ax.plot(order, [dd[dd.scheme == s].MAE.iloc[0] for s in order], marker="o", label=cfg)
    ax.set_title(f"{t}: MAE under different validation schemes"); ax.set_ylabel("MAE (log10)")
    ax.tick_params(axis="x", rotation=20); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(FIGS / f"05_validation_schemes_{'_'.join(TARGET_LIST)}.png", dpi=140); plt.close()
