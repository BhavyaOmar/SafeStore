"""
Phase 3 - dataset limitations: sample size, target distributions, missingness, estimated values,
material coverage, source-document effects, unit plausibility and leakage risks.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, RESULTS, FIGS, TARGETS, load_db, get_task, MATERIAL_CLASS, SEED

db = load_db()
summ = []

# ---------------------------------------------------------------- sample sizes & distributions
for tname, t in TARGETS.items():
    X, y, g = get_task(tname, measured_only=False)
    est = X[t["est"]].to_numpy()
    for label, mask in [("measured", ~est), ("estimated", est), ("all", np.ones(len(y), bool))]:
        yy, gg = y[mask], g[mask]
        summ.append(dict(target=tname, subset=label, rows=int(mask.sum()), papers=len(np.unique(gg)),
                         max_rows_one_paper=int(pd.Series(gg).value_counts().iloc[0]) if mask.sum() else 0,
                         log10_min=yy.min(), log10_p25=np.percentile(yy, 25), log10_median=np.median(yy),
                         log10_p75=np.percentile(yy, 75), log10_max=yy.max(), log10_std=yy.std(ddof=1)))
S = pd.DataFrame(summ); S.to_csv(RESULTS / "03_dataset_summary.csv", index=False)
print(S.round(2).to_string(index=False))

# ---------------------------------------------------------------- how much variance sits BETWEEN papers?
rows = []
for tname in TARGETS:
    X, y, g = get_task(tname, True)
    dfv = pd.DataFrame(dict(y=y, g=g))
    grand = dfv.y.mean()
    ss_tot = ((dfv.y - grand) ** 2).sum()
    ss_between = dfv.groupby("g").apply(lambda d: len(d) * (d.y.mean() - grand) ** 2).sum()
    # same on material class
    cls = X["base_material"].map(MATERIAL_CLASS).fillna("other")
    dfc = pd.DataFrame(dict(y=y, g=cls.to_numpy()))
    ss_between_c = dfc.groupby("g").apply(lambda d: len(d) * (d.y.mean() - grand) ** 2).sum()
    ss_between_m = pd.DataFrame(dict(y=y, g=X["base_material"].to_numpy())).groupby("g").apply(
        lambda d: len(d) * (d.y.mean() - grand) ** 2).sum()
    rows.append(dict(target=tname, rows=len(y), papers=dfv.g.nunique(),
                     share_variance_between_papers=ss_between / ss_tot,
                     share_variance_between_base_materials=ss_between_m / ss_tot,
                     share_variance_between_material_classes=ss_between_c / ss_tot))
V = pd.DataFrame(rows); V.to_csv(RESULTS / "03_variance_decomposition.csv", index=False)
print("\nShare of target variance explained by group identity (eta^2, measured rows):")
print(V.round(3).to_string(index=False))

# ---------------------------------------------------------------- missingness / imputation / provenance flags
n = len(db)
miss = pd.DataFrame({
    "item": ["secondary_material missing (-> 'none')", "thickness_is_assumed (default 100 um)",
             "thickness exactly 100 um", "T=23C and RH=50% exactly (likely default-imputed)",
             "is_native_standard = False", "OTR target missing", "WVTR target missing",
             "OTR flagged estimated (of non-missing)", "WVTR flagged estimated (of non-missing)"],
    "count": [int((db.secondary_material == "none").sum()), int(db.thickness_is_assumed.sum()),
              int((db.thickness_um == 100).sum()),
              int(((db.temperature_C == 23) & (db.RH_pct == 50)).sum()), int((~db.is_native_standard).sum()),
              int(db.OTR_cm3_m2_day.isna().sum()), int(db.WVTR_g_m2_day.isna().sum()),
              int(db.OTR_is_estimated[db.OTR_cm3_m2_day.notna()].sum()),
              int(db.WVTR_is_estimated[db.WVTR_g_m2_day.notna()].sum())]})
miss["of_rows"] = [n] * 7 + [int(db.OTR_cm3_m2_day.notna().sum()), int(db.WVTR_g_m2_day.notna().sum())]
miss["pct"] = (100 * miss["count"] / miss["of_rows"]).round(1)
miss.to_csv(RESULTS / "03_missingness_and_imputation.csv", index=False)
print("\n", miss.to_string(index=False))
print("\nEstimated-flag vs thickness_is_assumed (rows with OTR):")
print(pd.crosstab(db[db.OTR_cm3_m2_day.notna()].OTR_is_estimated, db[db.OTR_cm3_m2_day.notna()].thickness_is_assumed))

# ---------------------------------------------------------------- material coverage
db["material_class"] = db.base_material.map(MATERIAL_CLASS).fillna("other")
cov = []
for tname, t in TARGETS.items():
    X, y, g = get_task(tname, True)
    c = X.base_material.map(MATERIAL_CLASS).fillna("other")
    d = pd.DataFrame(dict(cls=c.to_numpy(), doc=g, y=y)).groupby("cls").agg(
        rows=("y", "size"), papers=("doc", "nunique"), log10_mean=("y", "mean"), log10_sd=("y", "std")).reset_index()
    d.insert(0, "target", tname); cov.append(d)
C = pd.concat(cov); C.to_csv(RESULTS / "03_material_class_coverage.csv", index=False)
print("\nCoverage by material class (measured rows):"); print(C.round(2).to_string(index=False))

# ---------------------------------------------------------------- unit plausibility: WVP -> WVTR with 1 atm vs vapour pressure
semi = pd.read_csv(ROOT / "data" / "semi-processed_2.csv")
th = semi["thickness_Updated_Num"].fillna(100e-6)
direct = semi["WVTR_Updated_Num"].notna()
der = (~direct) & semi["WVP_Updated_Num"].notna() & (semi["WVP_Unit"].astype(str).str.replace(" ", "") == "gm/m2Pas")
P_SAT_25C = 3169.0     # Pa, saturation vapour pressure of water at 25 C
wv_1atm = semi.loc[der, "WVP_Updated_Num"] / th[der] * 101325.0 * 86400.0
wv_vp = semi.loc[der, "WVP_Updated_Num"] / th[der] * P_SAT_25C * 86400.0
direct_gm2day = semi.loc[direct & (semi["WVTR_Unit"].astype(str).str.replace(" ", "") == "g/m2s"), "WVTR_Updated_Num"] * 86400.0
n_wv_tot = int(direct.sum() + (~direct & semi["WVP_Updated_Num"].notna()).sum())
n_ot_direct = int(semi["OTR_Updated_Num"].notna().sum())
n_ot_derived = int((semi["OTR_Updated_Num"].isna() & semi["OP_Updated_Num"].notna()).sum())
print(f"\nSource of targets in semi-processed_2.csv: WVTR reported directly in {int(direct.sum())} rows vs "
      f"derived from a permeability coefficient in {n_wv_tot - int(direct.sum())} rows "
      f"({100*(n_wv_tot-int(direct.sum()))/n_wv_tot:.0f}% derived); OTR direct {n_ot_direct} vs derived {n_ot_derived} "
      f"({100*n_ot_derived/(n_ot_direct+n_ot_derived):.0f}% derived).")
pd.DataFrame([dict(target="WVTR", direct=int(direct.sum()), derived_from_permeability=n_wv_tot - int(direct.sum())),
              dict(target="OTR", direct=n_ot_direct, derived_from_permeability=n_ot_derived)]).to_csv(RESULTS / "03_target_provenance.csv", index=False)
u = pd.DataFrame([
    dict(group="WVTR reported directly, converted to g/m2/day", n=int(direct_gm2day.notna().sum()),
         median=float(direct_gm2day.median()), p90=float(direct_gm2day.quantile(.9))),
    dict(group="WVTR derived from WVP, dP = 101,325 Pa (current code)", n=int(der.sum()), median=float(wv_1atm.median()), p90=float(wv_1atm.quantile(.9))),
    dict(group="same rows, dP = 3,169 Pa (sat. vapour pressure, 25 C)", n=int(der.sum()), median=float(wv_vp.median()), p90=float(wv_vp.quantile(.9))),
])
u.to_csv(RESULTS / "03_wvtr_unit_check.csv", index=False)
print("\nWVTR unit check:"); print(u.to_string(index=False))
print("log10 inflation if 1 atm used instead of 3.169 kPa:", round(np.log10(101325 / P_SAT_25C), 2))

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, (tname, t) in zip(axes, TARGETS.items()):
    X, y, g = get_task(tname, False)
    est = X[t["est"]].to_numpy()
    bins = np.linspace(-6, 20, 53)
    ax.hist(y[~est], bins=bins, alpha=.8, label=f"measured (n={(~est).sum()})", color="#2a6fbb")
    ax.hist(y[est], bins=bins, alpha=.7, label=f"flagged estimated (n={est.sum()})", color="#d95f02")
    ax.set_title(f"log10 {tname} [{t['unit']}]"); ax.legend(); ax.set_xlabel("log10(value)")
plt.tight_layout(); plt.savefig(FIGS / "03_target_distributions.png", dpi=140); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, tname in zip(axes, TARGETS):
    X, y, g = get_task(tname, True)
    vc = pd.Series(g).value_counts()
    ax.barh([f"paper {i+1}" for i in range(len(vc))], vc.values, color="#2a6fbb"); ax.invert_yaxis()
    ax.set_title(f"{tname}: measured rows per source paper (n={len(y)})"); ax.set_xlabel("rows")
plt.tight_layout(); plt.savefig(FIGS / "03_rows_per_paper.png", dpi=140); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for ax, tname in zip(axes, TARGETS):
    X, y, g = get_task(tname, True)
    codes = pd.factorize(g)[0]
    sc = ax.scatter(np.log10(X.thickness_um), y, c=codes, cmap="tab20", s=35, edgecolor="k", lw=.3)
    xs = np.linspace(np.log10(X.thickness_um).min(), np.log10(X.thickness_um).max(), 10)
    ax.plot(xs, y.mean() - (xs - xs.mean()), "k--", lw=1, label="slope -1 (TR = P/l)")
    ax.set_xlabel("log10 thickness (um)"); ax.set_ylabel(f"log10 {tname}"); ax.set_title(f"{tname} vs thickness (colour = paper)")
    ax.legend()
plt.tight_layout(); plt.savefig(FIGS / "03_thickness_vs_target.png", dpi=140); plt.close()
