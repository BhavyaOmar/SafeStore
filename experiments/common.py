"""
Shared utilities for the SafeStore barrier-property ML investigation.

Design rules (these are the "defensibility" rules of the whole study):
  * Every fitted step (imputer, encoder, scaler, model) lives INSIDE an sklearn
    Pipeline, so cross-validation never sees statistics from held-out rows.
  * The only things computed outside a Pipeline are deterministic, row-wise
    transforms (log10(thickness), a hand-written material-class lookup).  They
    use no information from any other row, so they cannot leak.
  * The unit of independence is the SOURCE DOCUMENT (paper), not the row.
    Rows from one paper share a lab, a film-casting protocol and a unit-
    conversion path, so we always hold out whole papers.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.features import (FeatureBuilder, FEATURE_LEVELS, MATERIAL_CLASS, HYDROPHILIC,  # noqa: E402
                         SECONDARY_CLASS, secondary_class)
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
for _p in (RESULTS, REPORTS, FIGS):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42
DATA_PATH = ROOT / "data" / "packaging_materials_db.csv"

TARGETS = {
    "OTR": dict(col="OTR_cm3_m2_day", est="OTR_is_estimated", unit="cm3/(m2 day)"),
    "WVTR": dict(col="WVTR_g_m2_day", est="WVTR_is_estimated", unit="g/(m2 day)"),
}

# --------------------------------------------------------------------------- #
# Domain lookups (hand-written, documented, deterministic)
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Data access
# --------------------------------------------------------------------------- #
def load_db() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    for c in ("material_type", "secondary_material", "base_material"):
        df[c] = df[c].astype(object).where(df[c].notna(), "none")
    for c in ("OTR_is_estimated", "WVTR_is_estimated", "thickness_is_assumed", "is_native_standard"):
        df[c] = df[c].astype(bool)
    return df


def get_task(target: str, measured_only: bool = True):
    """Return X (DataFrame), y (log10 target), groups (doc), full frame."""
    t = TARGETS[target]
    df = load_db()
    df = df[df[t["col"]].notna() & (df[t["col"]] > 0)].copy()
    if measured_only:
        df = df[~df[t["est"]]]
    df = df.reset_index(drop=True)
    y = np.log10(df[t["col"]].to_numpy())
    return df, y, df["doc"].to_numpy()


# --------------------------------------------------------------------------- #
# Feature sets
# --------------------------------------------------------------------------- #
def _split_cols(df: pd.DataFrame):
    cat = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in ("str", "string")]
    num = [c for c in df.columns if c not in cat]
    return cat, num


class _Prep(BaseEstimator, TransformerMixin):
    """FeatureBuilder + ColumnTransformer, columns discovered from the builder's output."""

    def __init__(self, level="original", scale=False):
        self.level = level
        self.scale = scale

    def fit(self, X, y=None):
        self.fb_ = FeatureBuilder(self.level)
        F = self.fb_.transform(X)
        cat, num = _split_cols(F)
        num_steps = [("imp", SimpleImputer(strategy="median"))]
        if self.scale:
            num_steps.append(("sc", StandardScaler()))
        cat_pipe = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="none")),
                             ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
        self.ct_ = ColumnTransformer([("cat", cat_pipe, cat), ("num", Pipeline(num_steps), num)])
        self.ct_.fit(F, y)
        return self

    def transform(self, X):
        return self.ct_.transform(self.fb_.transform(X))

    def get_feature_names_out(self):
        return self.ct_.get_feature_names_out()


MODELS = {
    "Dummy (mean)": lambda: DummyRegressor(strategy="mean"),
    "Dummy (median)": lambda: DummyRegressor(strategy="median"),
    "Linear Regression": lambda: LinearRegression(),
    "Ridge (a=3)": lambda: Ridge(alpha=3.0),
    "Ridge (a=30)": lambda: Ridge(alpha=30.0),
    "Lasso (a=0.1)": lambda: Lasso(alpha=0.1, max_iter=20000),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.7,
                                                   random_state=SEED, n_jobs=1),
    "Extra Trees": lambda: ExtraTreesRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.7,
                                               random_state=SEED, n_jobs=1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=0.05,
                                                           subsample=0.8, random_state=SEED),
    "GB (Huber loss)": lambda: GradientBoostingRegressor(loss="huber", n_estimators=100, max_depth=2,
                                                         learning_rate=0.05, subsample=0.8, random_state=SEED),
}
LINEAR = {"Linear Regression", "Ridge (a=3)", "Ridge (a=30)", "Lasso (a=0.1)"}


def make_pipeline(model_name: str, level: str = "original") -> Pipeline:
    return Pipeline([("prep", _Prep(level=level, scale=model_name in LINEAR)),
                     ("model", MODELS[model_name]())])


class ThicknessNormalised(BaseEstimator, RegressorMixin):
    """
    Physics-motivated target reformulation.

    For a homogeneous film, transmission rate  TR = P / l  (P = permeability,
    l = thickness), i.e.  log10 TR = log10 P - log10 l.  We therefore learn
    log10(P) := log10(TR) + log10(l)  and convert back with the row's own
    thickness at prediction time.  This removes a known deterministic term
    from what the ML model has to learn.
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.est_ = clone(self.estimator)
        self.est_.fit(X, np.asarray(y) + np.log10(X["thickness_um"].to_numpy(float)))
        return self

    def predict(self, X):
        return self.est_.predict(X) - np.log10(X["thickness_um"].to_numpy(float))


def make_estimator(model_name: str, level: str, normalise: bool = False):
    pipe = make_pipeline(model_name, level)
    return ThicknessNormalised(pipe) if normalise else pipe


# --------------------------------------------------------------------------- #
# Validation schemes
# --------------------------------------------------------------------------- #
def split_iter(scheme: str, X, groups, seed: int = SEED, n_repeats: int = 1):
    """Yield (train_idx, test_idx) for the named scheme."""
    n = len(X)
    if scheme == "LOGO-doc":                      # leave one paper out
        yield from LeaveOneGroupOut().split(X, groups=groups)
    elif scheme == "LOGO-material":               # leave one base material out
        yield from LeaveOneGroupOut().split(X, groups=X["base_material"].to_numpy())
    elif scheme == "random-5fold":                # row-level shuffle: ignores paper structure
        for r in range(n_repeats):
            yield from KFold(5, shuffle=True, random_state=seed + r).split(X)
    elif scheme == "group-5fold-doc":             # repeated shuffled grouped 5-fold
        uniq = np.unique(groups)
        for r in range(n_repeats):
            rng = np.random.RandomState(seed + r)
            perm = rng.permutation(uniq)
            k = min(5, len(uniq))
            folds = np.array_split(perm, k)
            for f in folds:
                te = np.isin(groups, f)
                yield np.where(~te)[0], np.where(te)[0]
    else:
        raise ValueError(scheme)


def cv_predict(estimator, X, y, groups, scheme="LOGO-doc", seed=SEED, n_repeats=1):
    """
    Out-of-fold predictions.  With repeats, returns the mean prediction per
    row over repeats (each row is predicted once per repeat) plus a per-repeat
    list so that metrics can be averaged over repeats.
    """
    preds = []
    rep_sets = []
    cur = np.full(len(X), np.nan)
    count = 0
    n_per_repeat = None
    for tr, te in split_iter(scheme, X, groups, seed, n_repeats):
        m = clone(estimator)
        m.fit(X.iloc[tr], y[tr])
        cur[te] = m.predict(X.iloc[te])
        count += len(te)
        if n_per_repeat is None:
            n_per_repeat = len(X)
        if count >= n_per_repeat:
            rep_sets.append(cur.copy())
            cur = np.full(len(X), np.nan)
            count = 0
    return rep_sets


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    r = spearmanr(y, p).correlation if np.std(p) > 0 else np.nan
    return dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))),
                R2=r2_score(y, p), Spearman=r, within_1log=float(np.mean(np.abs(y - p) <= 1.0)))


def summarise(rep_sets, y) -> dict:
    ms = [metrics(y, p) for p in rep_sets]
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ms[0]}


def cluster_bootstrap(y, p_model, p_base, groups, n_boot=2000, seed=SEED):
    """Resample whole papers; return 95% CI of MAE(model), MAE skill vs baseline, and RMSE."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in uniq}
    mae_m, skill = [], []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        a = np.mean(np.abs(y[idx] - p_model[idx]))
        b = np.mean(np.abs(y[idx] - p_base[idx]))
        mae_m.append(a)
        skill.append(1 - a / b)
    q = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    return dict(MAE_CI=q(mae_m), skill_CI=q(skill), P_skill_gt0=float(np.mean(np.array(skill) > 0)))
