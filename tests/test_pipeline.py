"""Guards for harmonisation and leakage errors (in-situ relabelling, ILC/IDC merging, duplicates,
leakage columns, out-of-fold preprocessing). Run: pytest -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from bcgrade import evaluate as ev, harmonise as H, models as M  # noqa: E402

RAW = ROOT / "data" / "raw"
needs_data = pytest.mark.skipif(not (RAW / "metabric").exists(), reason="run scripts/download_tabular.py first")


@pytest.fixture(scope="module")
def cdm():
    df, flow = H.build_all(RAW)
    return df


# ---------------------------------------------------------------- harmonisation rules
@needs_data
def test_grade_values_are_invasive_nottingham_only(cdm):
    assert set(cdm.grade.dropna().unique()) <= {1.0, 2.0, 3.0}


@needs_data
def test_no_in_situ_relabelled_as_invasive(cdm):
    assert set(cdm["histo"].dropna().unique()) <= {"idc", "ilc", "mixed", "other"}
    raw = pd.read_csv(RAW / "broad" / "data_clinical_sample.txt", sep="\t", comment="#")
    dcis = set(raw.loc[raw.CANCER_TYPE_DETAILED.str.contains("In Situ", na=False), "PATIENT_ID"])
    assert dcis and not dcis & set(cdm.patient_id)


@needs_data
def test_lobular_not_merged_with_ductal(cdm):
    met = cdm[cdm.cohort == "METABRIC"]
    assert (met["histo"] == "ilc").sum() > 100 and (met["histo"] == "idc").sum() > 1000


@needs_data
def test_one_row_per_patient(cdm):
    assert not cdm.duplicated(["cohort", "patient_id"]).any()


def test_leakage_columns_never_in_feature_sets():
    # grade-encoding columns, stage, and (S11-S12) survival outcomes are never predictors of grade
    for leak in ["grade", "cohort"] + H.LEAKAGE_COLUMNS:
        assert leak not in H.FEATURES_FULL and leak not in H.FEATURES_CORE
    assert {"npi", "tubule", "pleo", "mitotic", "stage", "os_months", "os_event", "bcss_event",
            "rfs_months", "rfs_event"} <= set(H.LEAKAGE_COLUMNS)


def test_t_category_cutpoints():
    assert [H._t_from_size(x) for x in [5, 20, 20.1, 50, 51]] == [1, 1, 2, 2, 3]
    assert [H._n_from_code(x) for x in ["N0", "N0(i+)", "N1mi", "pN2a", "NX"]][:4] == [0, 0, 1, 1]


# ---------------------------------------------------------------- in-fold fitting
def test_imputer_and_scaler_are_fitted_inside_pipeline():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    X.iloc[::7, 1] = np.nan
    y = rng.integers(0, 3, 300)
    pipe, _ = M.make_model("mlr")
    tr = np.arange(150)
    pipe.fit(X.iloc[tr], y[tr])
    assert np.allclose(pipe.named_steps["scale"].mean_[0], X.iloc[tr, 0].mean(), atol=1e-8)
    assert not np.allclose(pipe.named_steps["scale"].mean_[0], X.iloc[:, 0].mean(), atol=1e-6)


def test_smote_only_in_training_step():
    pipe, _ = M.make_model("knn", smote=True)
    assert "smote" in pipe.named_steps
    X = pd.DataFrame(np.random.default_rng(1).normal(size=(90, 3)))
    y = np.r_[np.zeros(60), np.ones(20), 2 * np.ones(10)].astype(int)
    pipe.fit(X, y)
    assert pipe.predict_proba(X).shape == (90, 3)  # predict never resamples


def test_ordinal_logit_recovers_direction():
    rng = np.random.default_rng(2)
    x = rng.normal(size=2000)
    lat = 1.5 * x + rng.logistic(size=2000)
    y = np.digitize(lat, [-1, 1])
    m = M.OrdinalLogit(alpha=1e-6).fit(x[:, None], y)
    assert 1.2 < m.coef_[0] < 1.8
    assert np.allclose(m.predict_proba(x[:, None]).sum(1), 1)


def test_balanced_rule_and_raking():
    P = np.array([[0.5, 0.4, 0.1], [0.3, 0.3, 0.4]])
    assert list(ev.balanced_rule(P, [0.8, 0.15, 0.05])) == [1, 2]
    d = pd.DataFrame({"a": [0, 0, 0, 1, 1, 0], "b": ["x", "y", "x", "y", "x", "y"]})
    w = ev.rake(d, {"a": {0: 0.5, 1: 0.5}, "b": {"x": 0.5, "y": 0.5}})
    assert abs(np.average(d.a == 1, weights=w) - 0.5) < 1e-6


def test_mi_classifier_pools_distinct_imputations():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    X.iloc[::4, 0] = np.nan
    y = (X.b + rng.normal(size=200) > 0).astype(int).to_numpy()
    mi = M.MIClassifier(LogisticRegression(), m=5, seed=1).fit(X, y)
    import copy
    imps = [copy.deepcopy(p).named_steps["impute"].transform(M.to_float_array(X))[::4, 0] for p in mi.pipes_]
    assert len({tuple(np.round(v, 6)) for v in imps}) == 5          # 5 distinct imputations
    P = np.mean([copy.deepcopy(p).predict_proba(X) for p in mi.pipes_], axis=0)
    assert np.allclose(mi.predict_proba(X), P)                       # predictions are averaged


@needs_data
def test_duke_excludes_in_situ_and_keeps_components_out(cdm):
    d = cdm[cdm.cohort == "Duke MRI"]
    assert len(d) > 900 and set(d.grade.dropna().unique()) <= {1.0, 2.0, 3.0}
    assert "tubule" not in H.FEATURES_FULL and "pleo" not in H.FEATURES_CORE


# ---------------------------------------------------------------- v0.2 additions
def test_orc_bounds():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    assert ev.orc(y, np.tile([0.2, 0.3, 0.5], (300, 1))) == pytest.approx(0.5)
    assert ev.orc(y, np.eye(3)[y]) == pytest.approx(1.0)
    assert ev.orc(y, np.eye(3)[2 - y]) == pytest.approx(0.0)


def test_multinomial_recalibration_of_calibrated_predictions():
    rng = np.random.default_rng(1)
    n = 20000
    X = rng.normal(size=(n, 2))
    eta = np.column_stack([np.zeros(n), 0.3 + X[:, 0], -0.2 + 1.5 * X[:, 1]])
    P = np.exp(eta) / np.exp(eta).sum(1, keepdims=True)
    y = (rng.random(n)[:, None] > np.cumsum(P, 1)[:, :2]).sum(1)
    r = ev.multinomial_recalibration(y, P)
    assert abs(r["mcal_int_g2"]) < 0.06 and abs(r["mcal_int_g3"]) < 0.06
    assert abs(r["mcal_slope_g2"] - 1) < 0.06 and abs(r["mcal_slope_g3"] - 1) < 0.06
    # a prevalence shift moves the intercepts, not the slopes
    keep = (y != 2) | (rng.random(n) < 0.4)
    r2 = ev.multinomial_recalibration(y[keep], P[keep])
    assert r2["mcal_int_g3"] < -0.6 and abs(r2["mcal_slope_g3"] - 1) < 0.08


def test_meta_analysis_homogeneous_and_prediction_interval():
    r = ev.reml_meta([0.5, 0.5, 0.5, 0.5], [0.1, 0.1, 0.1, 0.1])
    assert r["mu"] == pytest.approx(0.5) and r["tau2"] == pytest.approx(0.0, abs=1e-9)
    r = ev.reml_meta([0.1, 0.3, 0.35, 0.65, 0.45], [0.1, 0.12, 0.2, 0.15, 0.1])
    assert r["tau2"] > 0 and r["pi_lo"] < r["lo"] < r["mu"] < r["hi"] < r["pi_hi"]
    assert np.isnan(ev.reml_meta([0.1, 0.3], [0.1, 0.1])["pi_lo"])  # k = 2: no prediction interval


def test_repeat_bootstrap_is_paired_and_matches_point_estimate():
    rng = np.random.default_rng(2)
    n, R = 400, 3
    y = rng.integers(0, 3, n)
    P = rng.dirichlet([1, 1, 1], size=(R, n)) * 0.85 + 0.15 * np.eye(3)[y][None]
    PR = np.tile(np.bincount(y, minlength=3) / n, (R, n, 1))
    d1 = ev.repeat_boot_draws(y, P, PR, B=50, seed=3)
    d2 = ev.repeat_boot_draws(y, P, PR, B=50, seed=3)
    assert np.allclose(d1["macro_auc"], d2["macro_auc"])            # same seed -> same patients
    est = np.mean([ev.fast_metrics(y, P[r], PR[r])["macro_auc"] for r in range(R)])
    assert np.nanpercentile(d1["macro_auc"], 2.5) < est < np.nanpercentile(d1["macro_auc"], 97.5)


def test_cox_matches_statsmodels_and_concordance():
    import statsmodels.api as sm
    from bcgrade import survival as S
    rng = np.random.default_rng(4)
    n = 600
    X = rng.normal(size=(n, 3))
    T = np.round(rng.exponential(1 / np.exp(X @ [0.5, -0.3, 0.2])), 1) + 0.1   # rounded -> tied times
    C = rng.exponential(2, n)
    t, e = np.minimum(T, C), (T <= C).astype(int)
    b, se, _ = S.cox_fit(t, e, X)
    f = sm.PHReg(t, X, status=e, ties="breslow").fit()
    assert np.allclose(b, f.params, atol=1e-6) and np.allclose(se, f.bse, atol=1e-6)
    assert S.concordance(t, e, -t) == pytest.approx(1.0) and 0.6 < S.concordance(t, e, X @ b) < 0.8
    q, s_, lo, hi = S.rubin(np.array([[1.0], [1.2], [0.8]]), np.array([[0.04], [0.04], [0.04]]))
    assert q[0] == pytest.approx(1.0) and s_[0] > 0.2 and lo[0] < 1 < hi[0]


def test_survival_outcomes_never_reach_the_grade_design_matrix():
    df = pd.DataFrame({"age": [50.0], "postmeno": [1.0], "er": [1.0], "pr": [1.0], "her2": [0.0], "histo": ["idc"],
                       "t_cat": [1.0], "n_pos": [0.0], "os_months": [10.0], "bcss_event": [1.0]})
    cols = set(M.design(df, H.FEATURES_FULL).columns)
    assert not cols & set(H.LEAKAGE_COLUMNS)


def _fitted(name, n=600, seed=5):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"age": rng.normal(60, 12, n), "postmeno": rng.integers(0, 2, n).astype(float),
                       "er": rng.integers(0, 2, n).astype(float), "pr": rng.integers(0, 2, n).astype(float),
                       "her2": rng.integers(0, 2, n).astype(float),
                       "histo": rng.choice(["idc", "ilc", "mixed", "other"], n),
                       "t_cat": rng.integers(1, 4, n).astype(float), "n_pos": rng.integers(0, 2, n).astype(float)})
    y = np.clip(np.round(1.2 - df.er + 0.5 * df.her2 + 0.3 * df.t_cat + rng.normal(0, 0.8, n)), 0, 2).astype(int)
    X = M.design(df, H.FEATURES_FULL)
    Xm = X.copy()
    Xm.iloc[::7, 2] = np.nan                                   # the pipeline imputes; the table needs complete rows
    pipe = M.make_model(name, 0)[0].fit(Xm, y)
    return pipe, X


@pytest.mark.parametrize("name", ["mlr", "ordinal"])
def test_exported_coefficients_reproduce_pipeline_probabilities(name):
    pipe, X = _fitted(name)
    tab = M.coef_table(pipe, list(X.columns))
    rows = X.sample(20, random_state=0)
    assert np.allclose(M.predict_from_table(tab, rows), pipe.predict_proba(rows), atol=1e-6)


@needs_data
def test_published_coefficients_reproduce_metabric_predictions(cdm):
    """S4 acceptance: probabilities from results/e11_lr_coefficients.csv equal pipeline.predict_proba
    on 20 random complete METABRIC rows (the pipeline is refitted here at the published penalty)."""
    import json
    f = ROOT / "results" / "e11_lr_coefficients.csv"
    if not f.exists():
        pytest.skip("run experiments/run.py e11 first")
    tab = pd.read_csv(f)
    info = json.load(open(ROOT / "results" / "e11_model.json"))
    d = cdm[(cdm.cohort == "METABRIC") & cdm.grade.notna()]
    X, y = M.design(d, H.FEATURES_FULL), (d.grade.to_numpy() - 1).astype(int)
    C = float(info["models"]["full|mlr"]["params"]["clf__C"])
    pipe = M.make_model("mlr", 20261017)[0].set_params(clf__C=C).fit(X, y)
    rows = X.dropna().sample(20, random_state=0)
    t = tab[(tab.features == "full") & (tab.model == "mlr")]
    assert np.allclose(M.predict_from_table(t, rows), pipe.predict_proba(rows), atol=1e-6)


def test_prior_shift_recovers_local_prevalence_direction():
    P = np.array([[0.2, 0.5, 0.3]])
    Q = M.prior_shift(P, [0.1, 0.4, 0.5], [0.1, 0.4, 0.5])
    assert np.allclose(P, Q)
    Q = M.prior_shift(P, [0.1, 0.4, 0.5], [0.1, 0.55, 0.35])
    assert Q[0, 2] < P[0, 2] and Q.sum() == pytest.approx(1.0)


def test_masking_mechanisms_hit_the_target_rate():
    from bcgrade import utility as U
    rng = np.random.default_rng(6)
    n = 5000
    d = {"grade": rng.integers(1, 4, n), "age": rng.normal(60, 12, n), "er": rng.integers(0, 2, n).astype(float)}
    for mech, pars in [("mcar", {}), ("mar", {"age_sd": 0.5, "er": 1.0}), ("mnar", {"g1": 1.0, "g2": 0.5})]:
        p = U.mask_probability(d, mech, 0.4, pars)
        assert p.mean() == pytest.approx(0.4, abs=1e-6)
    p = U.mask_probability(d, "mnar", 0.4, {"g1": 1.0, "g2": 0.5})
    assert p[d["grade"] == 1].mean() > p[d["grade"] == 3].mean()
    assert list(U.npi_group([10, 30, 60], [0, 2, 6], [1, 2, 3])) == [0, 1, 2]


def test_s14_anchors_are_sensitivity_only_and_joint_raking_hits_subtype_targets():
    """S14: added series never enter the primary transport analysis; invasive-only rule holds for every
    series that is used; raking on the joint subtype reproduces the published subtype shares."""
    import yaml
    anchors = yaml.safe_load(open(ROOT / "configs" / "anchors.yaml"))
    primary = {k for k, v in anchors.items() if v.get("role") != "s14" and v.get("er_pos") is not None}
    assert primary == {"saudi_kussaibi2021", "saudi_durrani2025"}
    for k, v in anchors.items():
        if v.get("role") == "s14":
            assert v.get("er_pos") is None and v.get("v2") == "pending", k
            assert ("grade_counts" in v) != (v.get("use") == "not_used"), k   # unused series carry no grade_counts
    rng = np.random.default_rng(3)
    lev = ["hr_pos_her2_neg", "hr_pos_her2_pos", "hr_neg_her2_pos", "tn"]
    d = pd.DataFrame({"subtype": rng.choice(lev, 3000, p=[0.7, 0.1, 0.05, 0.15]),
                      "age_c": rng.choice([1.0, 0.0], 3000, p=[0.3, 0.7])})
    cnt = anchors["saudi_alshamsan2022"]["subtype_counts"]
    tg = {"subtype": {k: c / sum(cnt.values()) for k, c in cnt.items()}, "age_c": {1.0: 0.5, 0.0: 0.5}}
    w = ev.rake(d, tg)
    for k, share in tg["subtype"].items():
        assert abs(np.average(d.subtype == k, weights=w) - share) < 1e-6
    assert abs(np.average(d.age_c == 1.0, weights=w) - 0.5) < 1e-6
