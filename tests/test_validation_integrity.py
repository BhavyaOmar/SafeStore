"""Guards against the classic evaluation mistakes (leakage / non-grouped splits)."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from common import get_task, make_pipeline, cv_predict, split_iter, ThicknessNormalised


def test_grouped_schemes_never_share_a_paper_between_train_and_test():
    X, y, g = get_task("WVTR", True)
    for scheme in ("LOGO-doc", "group-5fold-doc"):
        for tr, te in split_iter(scheme, X, g, n_repeats=2):
            assert set(g[tr]).isdisjoint(set(g[te])), scheme


def test_random_kfold_DOES_share_papers_which_is_why_it_is_optimistic():
    X, y, g = get_task("WVTR", True)
    shared = [len(set(g[tr]) & set(g[te])) for tr, te in split_iter("random-5fold", X, g)]
    assert min(shared) > 0


def test_oof_predictions_do_not_depend_on_held_out_labels():
    """Change ONLY the held-out paper's labels; its out-of-fold predictions must not move."""
    X, y, g = get_task("WVTR", True)
    est = make_pipeline("Ridge (a=3)", "class_env")
    paper = np.unique(g)[3]
    y2 = y.copy(); y2[g == paper] += 5.0
    p1 = cv_predict(est, X, y, g, "LOGO-doc")[0]
    p2 = cv_predict(est, X, y2, g, "LOGO-doc")[0]
    assert np.allclose(p1[g == paper], p2[g == paper])


def test_preprocessing_statistics_come_from_training_rows_only():
    X, y, g = get_task("WVTR", True)
    tr = np.where(g != np.unique(g)[0])[0]
    pipe = make_pipeline("Ridge (a=3)", "class_env").fit(X.iloc[tr], y[tr])
    sc = pipe.named_steps["prep"].ct_.named_transformers_["num"].named_steps["sc"]
    F = pipe.named_steps["prep"].fb_.transform(X.iloc[tr])
    num = pipe.named_steps["prep"].ct_.transformers_[1][2]
    assert np.allclose(sc.mean_, F[num].mean().to_numpy())


def test_thickness_normalisation_round_trips():
    X, y, g = get_task("OTR", True)
    est = ThicknessNormalised(make_pipeline("Dummy (mean)", "logthick")).fit(X, y)
    pred = est.predict(X)
    logP = y + np.log10(X.thickness_um.to_numpy(float))
    assert np.allclose(pred + np.log10(X.thickness_um.to_numpy(float)), logP.mean())
