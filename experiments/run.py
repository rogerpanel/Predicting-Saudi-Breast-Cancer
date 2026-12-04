#!/usr/bin/env python3
"""Run experiments E1-E14. Results go to results/ (CSV/JSON/NPZ); report.py turns them into
LaTeX tables and figures.

    python experiments/run.py all            # everything
    python experiments/run.py e2 e3          # selected stages
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bcgrade import describe, evaluate as ev, harmonise as H, models as M  # noqa: E402

warnings.filterwarnings("ignore")
CFG = yaml.safe_load(open(ROOT / "configs" / "experiment.yaml"))
SEED = CFG["seed"]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load():
    p = ROOT / "data" / "processed" / "cdm.csv"
    if p.exists() and "bcss_event" not in pd.read_csv(p, nrows=0).columns:
        p.unlink()  # cache written before the survival columns (S11) were added
    if not p.exists():
        df, flow = H.build_all(ROOT / "data" / "raw")
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        flow.to_csv(RES / "e1_flow.csv", index=False)
    return pd.read_csv(p, low_memory=False)


def xy(df, feats):
    d = df[df.grade.notna()]
    return M.design(d, feats), (d.grade.to_numpy() - 1).astype(int), d


def fit_tuned(name, X, y, seed, smote=False, inner=None):
    pipe, grid = M.make_model(name, seed, smote)
    if not grid:
        return clone(pipe).fit(X, y), {}
    gs = GridSearchCV(pipe, grid, cv=StratifiedKFold(inner or CFG["cv"]["inner_folds"], shuffle=True,
                                                     random_state=seed),
                      scoring=CFG["cv"]["scoring"], n_jobs=2, refit=True)
    gs.fit(X, y)
    return gs.best_estimator_, gs.best_params_


def prior_of(y):
    return np.bincount(y, minlength=3) / len(y)


def optional_models():
    """Optional models (TabPFN) are used only if they can actually be fitted here; status is logged."""
    ok, status = [], {}
    for name in CFG.get("optional_models", []):
        try:
            rng = np.random.default_rng(0)
            Xs = pd.DataFrame(rng.normal(size=(60, 3)))
            M.make_model(name, SEED)[0].fit(Xs, np.arange(60) % 3)
            ok.append(name)
            status[name] = "available"
        except Exception as e:  # noqa: BLE001
            status[name] = f"not run: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
    json.dump(status, open(RES / "optional_models_status.json", "w"), indent=2)
    return ok


def models_run():
    return CFG["ladder"] + [m for m in CFG.get("optional_models", []) if (RES / f"e2_oof_{m}.npz").exists()]


def add_delta(row, y, P, Pref, key="d"):
    d = ev.paired_delta(y, P, Pref, B=CFG["bootstrap"], seed=SEED)
    for k, (e, lo, hi, p) in d.items():
        row.update({f"{key}_{k}": e, f"{key}_{k}_lo": lo, f"{key}_{k}_hi": hi, f"{key}_{k}_p": p})
    return row


def rep_summary(y, P, PR, ref=None):
    """Summary of repeated-CV out-of-fold predictions with ONE estimator (S3): the point estimate is
    the mean over repeats of the per-repeat metric, and its 95% CI -- and the paired difference
    versus ``ref`` = (mean metrics, bootstrap draws) of a reference model on the same patients and
    folds -- come from a patient-level bootstrap applied within every repeat (same resampled patients
    for all repeats and both models). Returns (summary dict, per-repeat rows, draws)."""
    rows = [ev.metrics(y, P[r], PR[r]) for r in range(P.shape[0])]
    s = pd.DataFrame(rows).mean().to_dict()
    d = ev.repeat_boot_draws(y, P, PR, B=CFG["bootstrap"], seed=SEED)
    for k in ev.BOOT_KEYS:
        s[f"{k}_lo"], s[f"{k}_hi"] = np.nanpercentile(d[k], [2.5, 97.5])
    s["auc_rep_sd"] = float(np.std([r["macro_auc"] for r in rows], ddof=1)) if len(rows) > 1 else np.nan
    if ref is not None:
        for k in ev.AUC_KEYS:
            e, lo, hi, pv = ev.paired_from_draws(s[k] - ref[0][k], d[k] - ref[1][k])
            s.update({f"d_{k}": e, f"d_{k}_lo": lo, f"d_{k}_hi": hi, f"d_{k}_p": pv})
    return s, rows, d


# ----------------------------------------------------------------------------- E1
def e1(df):
    log("E1 descriptive + associations")
    rows = []
    for c, g in df.groupby("cohort", sort=False):
        gg = g[g.grade.notna()] if g.grade.notna().any() else g
        r = {"cohort": c, "n": len(gg), "age_median": gg.age.median(),
             "age_q1": gg.age.quantile(.25), "age_q3": gg.age.quantile(.75),
             "age_le50": (gg.age <= 50).mean() if gg.age.notna().any() else np.nan}
        for v in ["er", "pr", "her2", "postmeno", "n_pos"]:
            r[v] = gg[v].mean()
            r[v + "_miss"] = gg[v].isna().mean()
        for k in [1, 2, 3]:
            r[f"t{k}"] = (gg.t_cat == k).sum() / gg.t_cat.notna().sum() if gg.t_cat.notna().any() else np.nan
            r[f"g{k}"] = (gg.grade == k).mean() if gg.grade.notna().any() else np.nan
        for h in ["idc", "ilc", "mixed", "other"]:
            r[h] = (gg["histo"] == h).sum() / gg["histo"].notna().sum() if gg["histo"].notna().any() else np.nan
        rows.append(r)
    pd.DataFrame(rows).to_csv(RES / "e1_cohorts.csv", index=False)
    at = describe.association_table(df, ["METABRIC", "MSK-2018"], B=CFG["bootstrap"], seed=SEED)
    at.to_csv(RES / "e1_associations.csv", index=False)


# ----------------------------------------------------------------------------- E2
def e2(df, models=None, append=False):
    log("E2 nested repeated CV on METABRIC (full CDM features)")
    X, y, _ = xy(df[df.cohort == CFG["dev_cohort"]], H.FEATURES_FULL)
    R, K = CFG["cv"]["repeats"], CFG["cv"]["outer_folds"]
    out, per_rep, chosen = {}, [], []
    for name in (models if models is not None else CFG["ladder"] + optional_models()):
        t0 = time.time()
        P = np.zeros((R, len(y), 3))
        PR = np.zeros((R, len(y), 3))
        for r in range(R):
            skf = StratifiedKFold(K, shuffle=True, random_state=SEED + r)
            for f, (tr, te) in enumerate(skf.split(X, y)):
                est, bp = fit_tuned(name, X.iloc[tr], y[tr], SEED + r)
                P[r, te] = est.predict_proba(X.iloc[te])
                PR[r, te] = prior_of(y[tr])
                chosen.append({"model": name, "repeat": r, "fold": f, **{k: str(v) for k, v in bp.items()}})
            m = ev.metrics(y, P[r], PR[r])
            per_rep.append({"model": name, "repeat": r, **m})
        out[name] = P
        np.savez_compressed(RES / f"e2_oof_{name}.npz", P=P, PR=PR, y=y)
        log(f"   {name:9s} macroAUC={np.mean([d['macro_auc'] for d in per_rep if d['model']==name]):.3f}"
            f"  ({time.time()-t0:.0f}s)")
    hp = pd.DataFrame(chosen)
    if append and (RES / "e2_hyperparams.csv").exists():
        old = pd.read_csv(RES / "e2_hyperparams.csv")
        hp = pd.concat([old[~old.model.isin(hp.model.unique())], hp], ignore_index=True)
    hp.to_csv(RES / "e2_hyperparams.csv", index=False)
    e2s(df)


def e2opt(df):
    """Add optional models (TabPFN) to E2 without re-running the primary ladder (needs HF_TOKEN)."""
    opt = optional_models()
    if not opt:
        log("   no optional model available -- see results/optional_models_status.json")
        return
    e2(df, models=opt, append=True)


def e2s(df):
    """Summaries for E2 from the saved out-of-fold predictions (re-runnable without refitting).
    Primary estimator: see ``rep_summary``. Sensitivity columns (``*_avgoof``, ``davg_*``) repeat the
    v1 analysis on repeat-averaged out-of-fold predictions, which is a bagged predictor and therefore
    favours high-variance learners."""
    log("E2 summary (mean of per-repeat metrics; within-repeat patient bootstrap; paired delta vs LR)")
    per_rep, summ = [], []
    zr = np.load(RES / "e2_oof_mlr.npz")
    Pref = zr["P"].mean(0)
    sref, rows_ref, dref = rep_summary(zr["y"], zr["P"], zr["PR"])
    for name in models_run():
        z = np.load(RES / f"e2_oof_{name}.npz")
        y = z["y"]
        s, rows, _ = (sref.copy(), rows_ref, dref) if name == "mlr" else rep_summary(y, z["P"], z["PR"], ref=(sref, dref))
        per_rep += [{"model": name, "repeat": r, **m} for r, m in enumerate(rows)]
        Pm, prior = z["P"].mean(0), z["PR"].mean(0)
        s["model"] = name
        s["macro_auc_avgoof"] = ev.fast_metrics(y, Pm, prior)["macro_auc"]
        if name != "mlr":
            add_delta(s, y, Pm, Pref, key="davg")
        summ.append(s)
    pd.DataFrame(per_rep).to_csv(RES / "e2_per_repeat.csv", index=False)
    pd.DataFrame(summ).to_csv(RES / "e2_summary.csv", index=False)


# ----------------------------------------------------------------------------- E3
def e3(df):
    log("E3 external validation + LODO")
    dev = df[df.cohort == CFG["dev_cohort"]]
    rows, store = [], {}
    for fs_name, feats, targets in [("full", H.FEATURES_FULL, CFG["external_full"]),
                                    ("core", H.FEATURES_CORE, CFG["external_core"])]:
        X, y, _ = xy(dev, feats)
        prior = prior_of(y)
        for name in ["mlr"] + [m for m in models_run() if m != "mlr"]:
            est, bp = fit_tuned(name, X, y, SEED, inner=5)
            for tgt in targets:
                Xt, yt, _ = xy(df[df.cohort == tgt], feats)
                P = est.predict_proba(Xt)
                m = ev.metrics(yt, P, prior)
                m.update(ev.bootstrap_with_se(yt, P, prior, B=CFG["bootstrap"], seed=SEED))
                m["g3_cal_int_se"] = ev.cal_intercept_se((yt == 2).astype(int), P[:, 2])[1]
                add_delta(m, yt, P, store[f"{fs_name}|mlr|{tgt}"][1]) if name != "mlr" else None
                rows.append({"design": "METABRIC->ext", "features": fs_name, "model": name, "target": tgt,
                             "n": len(yt), **m, "params": json.dumps({k: str(v) for k, v in bp.items()})})
                store[f"{fs_name}|{name}|{tgt}"] = (yt, P, prior)
    # LODO
    cohorts = CFG["lodo_cohorts"]
    for held in cohorts:
        tr = df[df.cohort.isin([c for c in cohorts if c != held])]
        X, y, _ = xy(tr, H.FEATURES_CORE)
        Xt, yt, _ = xy(df[df.cohort == held], H.FEATURES_CORE)
        prior = prior_of(y)
        for name in CFG["lodo_models"]:
            est, _ = fit_tuned(name, X, y, SEED)
            P = est.predict_proba(Xt)
            m = ev.metrics(yt, P, prior)
            m.update(ev.bootstrap_with_se(yt, P, prior, B=CFG["bootstrap"], seed=SEED))
            rows.append({"design": "LODO", "features": "core", "model": name, "target": held, "n": len(yt), **m})
            store[f"lodo|{name}|{held}"] = (yt, P, prior)
    ext = pd.DataFrame(rows)
    ext.to_csv(RES / "e3_external.csv", index=False)
    # S8: random-effects meta-analysis of external performance across cohorts (per feature set and model)
    meta = []
    for (fs, name), g in ext[(ext.design == "METABRIC->ext") & (ext.model != "majority")].groupby(
            ["features", "model"], sort=False):
        for q in ev.AUC_KEYS:
            r = ev.reml_meta(ev.logit(g[q]), g[f"{q}_lse"])
            meta.append({"features": fs, "model": name, "quantity": q, "scale": "logit", "k": r["k"],
                         **{a: float(ev.expit(r[b])) for a, b in [("est", "mu"), ("lo", "lo"), ("hi", "hi"),
                                                                 ("pi_lo", "pi_lo"), ("pi_hi", "pi_hi")]},
                         "tau2": r["tau2"], "i2": r["i2"], "cohorts": ";".join(g.target)})
        r = ev.reml_meta(g.g3_cal_int, g.g3_cal_int_se)
        meta.append({"features": fs, "model": name, "quantity": "g3_cal_int", "scale": "identity", "k": r["k"],
                     "est": r["mu"], "lo": r["lo"], "hi": r["hi"], "pi_lo": r["pi_lo"], "pi_hi": r["pi_hi"],
                     "tau2": r["tau2"], "i2": r["i2"], "cohorts": ";".join(g.target)})
    pd.DataFrame(meta).to_csv(RES / "e3_meta.csv", index=False)
    np.savez_compressed(RES / "e3_preds.npz", **{k: np.concatenate([v[0][:, None], v[1]], 1)
                                                 for k, v in store.items()})


# ----------------------------------------------------------------------------- E4
def _cv_oof(X, y, name, groups=None, fixed=None, folds=5):
    """Repeated 5-fold CV (CFG repeats; seed SEED + r as in E2). Returns out-of-fold P and training
    priors, shape (R, n, 3). ``groups`` -> patient-grouped, stratified folds. ``fixed`` -> an
    untuned pipeline; otherwise the model is tuned in the inner loop exactly as in E2."""
    R = CFG["cv"]["repeats"]
    P = np.zeros((R, len(y), 3))
    PR = np.zeros((R, len(y), 3))
    for r in range(R):
        seed = SEED + r
        if groups is not None:
            it = StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups)
        else:
            it = StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y)
        for tr, te in it:
            est = clone(fixed).fit(X.iloc[tr], y[tr]) if fixed is not None else fit_tuned(name, X.iloc[tr], y[tr], seed)[0]
            pp = np.zeros((len(te), 3))
            pp[:, est.classes_] = est.predict_proba(X.iloc[te])  # a tiny training fold can lack a grade
            P[r, te], PR[r, te] = pp, prior_of(y[tr])
    return P, PR


def _leak_row(scenario, model, yh, oh, yl, ol, groups=None, paired=True, label=None):
    inf, lo, hi = ev.boot_inflation(yh, oh[0], yl, ol[0], B=CFG["bootstrap"], seed=SEED, groups=groups, paired=paired)
    f1 = lambda y, o: float(np.mean([ev.fast_metrics(y, o[0][r], o[1][r])["macro_f1"] for r in range(o[0].shape[0])]))  # noqa: E731
    log(f"   {scenario[:34]:34s} {model:4s} honest {ev.macro_auc_rep(yh, oh[0]):.3f} leaky {ev.macro_auc_rep(yl, ol[0]):.3f}")
    return {"scenario": scenario, "model": model, "label": label or M.LABELS[model],
            "honest_auc": ev.macro_auc_rep(yh, oh[0]), "leaky_auc": ev.macro_auc_rep(yl, ol[0]),
            "inflation": inf, "infl_lo": lo, "infl_hi": hi, "honest_f1": f1(yh, oh), "leaky_f1": f1(yl, ol),
            "paired": paired, "repeats": CFG["cv"]["repeats"]}


def e4(df):
    """Leakage audit (S9): every honest/leaky pair uses the same repeated 5-fold CV as E2, and the
    inflation has a bootstrap 95% CI (paired on patients wherever both arms score the same rows)."""
    log("E4 leakage audit (repeated CV; bootstrap CI of the inflation)")
    rows = []
    met = df[df.cohort == "METABRIC"]
    # (a) target leakage: NPI = 0.2*size_cm + node stage + GRADE
    for name in ["mlr", "xgb"]:
        X, y, d = xy(met, H.FEATURES_FULL)
        honest = _cv_oof(X, y, name)
        X2 = X.copy()
        X2["npi"] = d.npi.to_numpy()
        leaky = _cv_oof(X2, y, name)
        rows.append(_leak_row("Target leakage: NPI as predictor (METABRIC)", name, y, honest, y, leaky))
    # (b) imputation + SMOTE before the split; the honest arm applies SMOTE inside each training fold
    hp = {"knn": {"clf__n_neighbors": 5}, "xgb": {"clf__max_depth": 4}}
    for name in ["knn", "xgb"]:
        X, y, _ = xy(met, H.FEATURES_FULL)
        honest = _cv_oof(X, y, name, fixed=M.make_model(name, SEED, smote=True)[0].set_params(**hp[name]))
        from imblearn.over_sampling import SMOTE
        Xa = M.to_float_array(X)
        Xi = pd.DataFrame(M._imputer(SEED).fit_transform(Xa), columns=X.columns)
        Xs, ys = SMOTE(random_state=SEED).fit_resample(Xi, y)
        leaky = _cv_oof(Xs.reset_index(drop=True), ys, name, fixed=M.make_model(name, SEED)[0].set_params(**hp[name]))
        rows.append(_leak_row("SMOTE + imputation before split (METABRIC)", name, y, honest, ys, leaky, paired=False))
    # (c) Nottingham component scores as predictors (Sanger, Duke)
    fixed = M.make_model("mlr", SEED)[0]
    for cohort, feats in [("Sanger", H.FEATURES_CORE), ("Duke MRI", H.FEATURES_FULL)]:
        X, y, d = xy(df[df.cohort == cohort], feats)
        honest = _cv_oof(X, y, "mlr", fixed=fixed)
        X2 = X.copy()
        for c in ["tubule", "pleo", "mitotic"]:
            X2[c] = d[c].to_numpy()
        leaky = _cv_oof(X2, y, "mlr", fixed=fixed)
        rows.append(_leak_row(f"Grade components as predictors ({cohort})", "mlr", y, honest, y, leaky))
    # (d) record-level vs patient-level splitting. MSK-2018 patients have several sequenced samples; the
    # harmonised row is duplicated once per sample to simulate multi-record leakage.
    msk = df[(df.cohort == "MSK-2018") & df.grade.notna()]
    rep = msk.loc[msk.index.repeat(msk.n_samples.fillna(1).astype(int))].reset_index(drop=True)
    X, y, d = xy(rep, H.FEATURES_FULL)
    groups = d.patient_id.to_numpy()
    for name, params, lab in [("knn", {"clf__n_neighbors": 1}, "1-NN"),
                              ("rf", {"clf__min_samples_leaf": 1}, "Random forest (leaf size 1)")]:
        fixed = M.make_model(name, SEED)[0].set_params(**params)
        leaky = _cv_oof(X, y, name, fixed=fixed)
        honest = _cv_oof(X, y, name, groups=groups, fixed=fixed)
        rows.append(_leak_row(f"Record-level split, {len(rep)} records / {msk.shape[0]} patients (MSK)", name,
                              y, honest, y, leaky, groups=groups, label=lab))
    pd.DataFrame(rows).to_csv(RES / "e4_leakage.csv", index=False)


# ----------------------------------------------------------------------------- E5
def e5(df):
    log("E5 calibration, recalibration, decision curves")
    th = np.round(np.arange(0.05, 0.86, 0.01), 2)
    curves, dca, cal, oe, mcur = [], [], [], [], []
    _, y, _ = xy(df[df.cohort == "METABRIC"], H.FEATURES_FULL)
    preds = np.load(RES / "e3_preds.npz")
    for name in ["mlr", "ordinal", "xgb"]:
        Pm = np.load(RES / f"e2_oof_{name}.npz")["P"].mean(0)
        sets = [("METABRIC (internal CV)", (y == 2).astype(int), Pm[:, 2])]
        multi = [("METABRIC (internal CV)", y, Pm)]
        oe.append({"model": name, "set": "METABRIC (internal CV)", **{f"obs_g{k+1}": np.mean(y == k) for k in range(3)},
                   **{f"pred_g{k+1}": Pm[:, k].mean() for k in range(3)}})
        for tgt in CFG["external_full"]:
            a = preds[f"full|{name}|{tgt}"]
            yt, Pt = a[:, 0].astype(int), a[:, 1:]
            oe.append({"model": name, "set": f"{tgt} (external)", **{f"obs_g{k+1}": np.mean(yt == k) for k in range(3)},
                       **{f"pred_g{k+1}": Pt[:, k].mean() for k in range(3)}})
            y3 = (yt == 2).astype(int)
            sets.append((f"{tgt} (external)", y3, Pt[:, 2]))
            multi.append((f"{tgt} (external)", yt, Pt))
            # intercept-only recalibration, 2-fold cross-fitted inside the external cohort
            lp = np.log(np.clip(Pt[:, 2], 1e-6, 1 - 1e-6) / (1 - np.clip(Pt[:, 2], 1e-6, 1 - 1e-6)))
            rec = np.zeros_like(lp)
            import statsmodels.api as sm
            for tr, te in StratifiedKFold(2, shuffle=True, random_state=SEED).split(lp, y3):
                a0 = sm.GLM(y3[tr], np.ones((len(tr), 1)), family=sm.families.Binomial(), offset=lp[tr]).fit().params[0]
                rec[te] = 1 / (1 + np.exp(-(lp[te] + a0)))
            sets.append((f"{tgt} (intercept-updated)", y3, rec))
        for label, yy_, PP in multi:      # S7: smoothed calibration curve for every grade
            for k in range(3):
                xs, ys = ev.calibration_curve_lowess((yy_ == k).astype(int), PP[:, k])
                sel = np.linspace(0, len(xs) - 1, min(len(xs), 200)).astype(int)
                mcur.append(pd.DataFrame({"model": name, "set": label, "grade": k + 1, "p": xs[sel], "obs": ys[sel]}))
        for label, yy, pp in sets:
            ci, cs = ev.cal_intercept_slope(yy, pp)
            from sklearn.metrics import roc_auc_score
            cal.append({"model": name, "set": label, "n": len(yy), "prev": yy.mean(), "mean_pred": pp.mean(),
                        "cal_int": ci, "cal_slope": cs, "auc": roc_auc_score(yy, pp),
                        "brier": np.mean((pp - yy) ** 2)})
            xs, ys = ev.calibration_curve_lowess(yy, pp)
            curves.append(pd.DataFrame({"model": name, "set": label, "p": xs, "obs": ys}))
            nb = ev.net_benefit(yy, pp, th)
            nb["model_name"], nb["set"] = name, label
            dca.append(nb)
    pd.DataFrame(cal).to_csv(RES / "e5_calibration.csv", index=False)
    pd.concat(mcur).to_csv(RES / "e5_curves_multiclass.csv", index=False)
    pd.DataFrame(oe).to_csv(RES / "e5_oe.csv", index=False)
    pd.concat(curves).to_csv(RES / "e5_curves.csv", index=False)
    pd.concat(dca).to_csv(RES / "e5_dca.csv", index=False)


# ----------------------------------------------------------------------------- E6
def e6(df):
    log("E6 SHAP plausibility + ordinal odds ratios")
    import shap
    from scipy import stats
    X, y, d = xy(df[df.cohort == "METABRIC"], H.FEATURES_FULL)
    est, _ = fit_tuned("xgb", X, y, SEED, inner=5)
    Xt = pd.DataFrame(est[:-1].transform(X), columns=X.columns)
    Xi = pd.DataFrame(est[:2].transform(X), columns=X.columns)  # to_array + impute (unscaled)
    sv = shap.TreeExplainer(est.named_steps["clf"]).shap_values(Xt)
    sv3 = sv[:, :, 2] if np.ndim(sv) == 3 else sv[2]
    exp = CFG["expected_direction"]
    rng = np.random.default_rng(SEED)
    rows = []
    for j, c in enumerate(X.columns):
        obs = X[c].notna().to_numpy()
        xv, s = Xi[c].to_numpy()[obs], sv3[obs, j]
        rho = stats.spearmanr(xv, s)[0] if np.std(xv) > 0 else np.nan
        bs = []
        for _ in range(500):
            i = rng.integers(0, len(s), len(s))
            bs.append(stats.spearmanr(xv[i], s[i])[0] if np.std(xv[i]) > 0 else np.nan)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        e = exp.get(c)
        rows.append({"feature": c, "mean_abs_shap": np.abs(sv3[:, j]).mean(), "direction_rho": rho,
                     "rho_lo": lo, "rho_hi": hi, "expected": e,
                     "agrees": (None if e is None else bool(np.sign(rho) == e and (lo > 0 if e > 0 else hi < 0)))})
    pd.DataFrame(rows).to_csv(RES / "e6_shap.csv", index=False)
    np.savez_compressed(RES / "e6_shap_values.npz", sv3=sv3, X=Xi.to_numpy(), cols=np.array(X.columns))
    # ordinal (proportional-odds) model on complete cases, interpretable units
    cc = d[H.FEATURES_FULL].copy()
    cc["grade"] = y
    cc = cc.dropna()
    Xo = M.design(cc, H.FEATURES_FULL)
    Xo["age"] = Xo["age"] / 10.0
    yo = cc.grade.to_numpy()
    fit = M.OrdinalLogit(alpha=1e-6).fit(Xo.to_numpy(), yo)
    boots = []
    for _ in range(500):
        i = rng.integers(0, len(yo), len(yo))
        boots.append(M.OrdinalLogit(alpha=1e-6).fit(Xo.to_numpy()[i], yo[i]).coef_)
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    pd.DataFrame({"term": Xo.columns, "beta": fit.coef_, "OR": np.exp(fit.coef_), "OR_lo": np.exp(lo),
                  "OR_hi": np.exp(hi), "n": len(yo)}).to_csv(RES / "e6_ordinal_or.csv", index=False)


# ----------------------------------------------------------------------------- E7
def _targets(anc, age_le50):
    """Raking targets from whatever marginals an anchor reports."""
    t = {}
    for v in ["er", "pr", "her2"]:
        if anc.get(f"{v}_pos") is not None:
            t[v] = {1.0: anc[f"{v}_pos"], 0.0: 1 - anc[f"{v}_pos"]}
    if anc.get("histology"):
        t["hist_r"] = dict(anc["histology"])
    a = anc.get("age_le50")
    a = age_le50 if a is None else a
    t["age_le50"] = {1.0: a, 0.0: 1 - a}
    return t


def _rake_frame(d):
    d = d.copy()
    d["hist_r"] = d["histo"].replace({"mixed": "idc"})
    d["age_le50"] = (d.age <= 50).astype(float).where(d.age.notna())
    return d


def e7(df):
    log("E7 Saudi case-mix transport (all anchors, pooled anchor, age sensitivity, bootstrap CIs)")
    anchors = yaml.safe_load(open(ROOT / "configs" / "anchors.yaml"))
    # primary analysis: the v1 anchors only (S14 series enter the labelled sensitivity analyses in e7s)
    anchors = {k: v for k, v in anchors.items() if v.get("role") != "s14"}
    rake_anchors = {k: v for k, v in anchors.items() if k.startswith("saudi_") and v.get("er_pos") is not None}
    preds = np.load(RES / "e3_preds.npz")
    prior_dev = prior_of(np.load(RES / "e2_oof_mlr.npz")["y"])
    rng = np.random.default_rng(SEED)
    rows, sens = [], []
    for akey, anc in rake_anchors.items():
        tg = _targets(anc, CFG["age_le50_default"])
        for cohort in CFG["transport_cohorts"]:
            _, y, d = xy(df[df.cohort == cohort], H.FEATURES_FULL)
            d = _rake_frame(d)
            w = ev.rake(d, tg)
            inc = w > 0
            # bootstrap CI of the re-weighted grade-3 share (resample patients, re-rake)
            bs = []
            idx = np.where(inc)[0]
            for _ in range(CFG["transport_boot"]):
                i = rng.choice(idx, len(idx))
                wb = ev.rake(d.iloc[i].reset_index(drop=True), tg)
                bs.append(np.average(y[i] == 2, weights=wb) if wb.sum() > 0 else np.nan)
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            base = {"anchor": akey, "anchor_label": anc["label"], "verified": anc["verified"], "cohort": cohort,
                    "raked_on": "+".join(tg), "n_raked": int(inc.sum()), "ess": ev.ess(w), "w_max": w.max(),
                    "rw_g3_lo": lo, "rw_g3_hi": hi}
            for k in range(3):
                base[f"obs_g{k+1}"] = np.mean(y[inc] == k)
                base[f"rw_g{k+1}"] = np.average(y[inc] == k, weights=w[inc])
                base[f"saudi_g{k+1}"] = anc["grade"][k + 1]
            for name in ["mlr", "ordinal", "xgb"]:
                if cohort == CFG["dev_cohort"]:
                    z = np.load(RES / f"e2_oof_{name}.npz")
                    P, prior = z["P"].mean(0), z["PR"].mean(0)[inc]
                else:
                    P = preds[f"full|{name}|{cohort}"][:, 1:]
                    prior = prior_dev
                m0 = ev.metrics(y[inc], P[inc], prior, calib=False)
                m1 = ev.metrics(y[inc], P[inc], prior, weights=w[inc], calib=False)
                r = dict(base, model=name, auc_unw=m0["macro_auc"], auc_w=m1["macro_auc"], f1_unw=m0["macro_f1"],
                         f1_w=m1["macro_f1"], g3auc_unw=m0["g3_auc"], g3auc_w=m1["g3_auc"])
                for k in range(3):
                    r[f"pred_g{k+1}"] = np.average(P[inc, k], weights=w[inc])
                rows.append(r)
            if anc.get("age_le50") is None and cohort == CFG["dev_cohort"]:
                for a in CFG["age_le50_sensitivity"]:
                    wa = ev.rake(d, _targets(anc, a))
                    ia = wa > 0
                    sens.append({"anchor": akey, "cohort": cohort, "age_le50": a, "ess": ev.ess(wa),
                                 **{f"rw_g{k+1}": np.average(y[ia] == k, weights=wa[ia]) for k in range(3)}})
    pd.DataFrame(rows).to_csv(RES / "e7_transport.csv", index=False)
    pd.DataFrame(sens).to_csv(RES / "e7_age_sensitivity.csv", index=False)
    # random-effects pooled published Saudi grade-3 (and grade-1) share across all anchors reporting it
    main = {k: v for k, v in anchors.items() if v.get("grade_counts") and v.get("use") != "pooled_sensitivity_only"}
    allg = {k: v for k, v in anchors.items() if v.get("grade_counts")}
    cnt = lambda d, g: [(k, v["grade_counts"][g], sum(v["grade_counts"].values())) for k, v in d.items()]  # noqa: E731
    pool = []
    for lab, lst in [("g3", cnt(main, 3)), ("g1", cnt(main, 1)), ("g3_all", cnt(allg, 3))]:
        p, lo, hi, tau2 = ev.dl_pool_logit([e for _, e, _ in lst], [n for _, _, n in lst])
        pool.append({"quantity": lab, "k_studies": len(lst), "n_total": int(sum(n for _, _, n in lst)), "pooled": p,
                     "lo": lo, "hi": hi, "tau2": tau2, "studies": ";".join(k for k, _, _ in lst)})
    pd.DataFrame(pool).to_csv(RES / "e7_pooled_saudi.csv", index=False)


# ----------------------------------------------------------------------------- E7s (S14)
SUBTYPES = ["hr_pos_her2_neg", "hr_pos_her2_pos", "hr_neg_her2_pos", "tn"]


def _s14_frame(d, age):
    """Raking frame with the anchor's own age cut and the hormone receptor x HER2 subtype."""
    d = _rake_frame(d)
    if age:
        a = (d.age <= age["cut"]) if age["inclusive"] else (d.age < age["cut"])
        d["age_c"] = a.astype(float).where(d.age.notna())
    else:
        d["age_c"] = d["age_le50"]
    hr = ((d.er == 1) | (d.pr == 1)).astype(float).where(d.er.notna() & d.pr.notna())
    st = np.select([(hr == 1) & (d.her2 == 0), (hr == 1) & (d.her2 == 1), (hr == 0) & (d.her2 == 1),
                    (hr == 0) & (d.her2 == 0)], SUBTYPES, default="")
    d["subtype"] = pd.Series(st, index=d.index).replace("", np.nan)
    return d


def _s14_targets(anc, scheme, rng=None):
    """Raking targets from published counts. rng=None: point estimate (counts / total; unreported age share
    0.50). With rng: one draw of every margin from its Jeffreys posterior (Beta / Dirichlet, counts + 0.5);
    an unreported age share is drawn from Uniform(0.40, 0.60)."""
    c, t = anc["counts"], {}

    def share(pos, neg):
        return pos / (pos + neg) if rng is None else rng.beta(pos + 0.5, neg + 0.5)

    def shares(cnt):
        v = np.array(list(cnt.values()), float)
        v = v / v.sum() if rng is None else rng.dirichlet(v + 0.5)
        return dict(zip(cnt, v))

    if scheme == "subtype":
        t["subtype"] = shares(anc["subtype_counts"])
    else:
        for v in ["er", "pr", "her2"]:
            if c.get(v):
                q = share(*c[v])
                t[v] = {1.0: q, 0.0: 1 - q}
    if c.get("histology"):
        t["hist_r"] = shares(c["histology"])
    if c.get("age"):
        q = share(*c["age"]["counts"])
    else:
        lo, hi = CFG["age_le50_sensitivity"][0], CFG["age_le50_sensitivity"][-1]
        q = CFG["age_le50_default"] if rng is None else rng.uniform(lo, hi)
    t["age_c"] = {1.0: q, 0.0: 1 - q}
    return t


def e7s(df):
    """S14: anchor uncertainty (probabilistic sensitivity analysis), joint (subtype) raking, further Saudi and
    Gulf anchors. Sensitivity analyses: the primary transport analysis (e7) is unchanged."""
    log("E7s transport sensitivity: anchor-margin draws, subtype raking, Saudi + Gulf anchors (S14)")
    anchors = yaml.safe_load(open(ROOT / "configs" / "anchors.yaml"))
    use = {k: v for k, v in anchors.items() if v.get("counts") and v.get("use") != "not_used"}
    preds = np.load(RES / "e3_preds.npz")
    B = CFG["transport_psa"]
    rows = []
    for akey, anc in use.items():
        g = anc["grade_counts"]
        ng = sum(g.values())
        schemes = (["margins"] if any(anc["counts"].get(v) for v in ["er", "pr", "her2"]) else []) + \
                  (["subtype"] if anc.get("subtype_counts") else [])
        for cohort in CFG["transport_cohorts"]:
            _, y, d = xy(df[df.cohort == cohort], H.FEATURES_FULL)
            d = _s14_frame(d, anc["counts"].get("age")).reset_index(drop=True)
            P = (np.load(RES / "e2_oof_mlr.npz")["P"].mean(0) if cohort == CFG["dev_cohort"]
                 else preds[f"full|mlr|{cohort}"][:, 1:])
            for scheme in schemes:
                rng = np.random.default_rng([SEED, list(use).index(akey), CFG["transport_cohorts"].index(cohort),
                                             schemes.index(scheme)])
                tg = _s14_targets(anc, scheme)
                w = ev.rake(d, tg)
                inc = w > 0
                dr = []
                for _ in range(B):
                    wb = ev.rake(d, _s14_targets(anc, scheme, rng))
                    pub = rng.beta(g[3] + 0.5, ng - g[3] + 0.5)
                    dr.append((np.average(y == 2, weights=wb), np.average(P[:, 2], weights=wb), ev.ess(wb), pub))
                dr = np.array(dr)
                q = lambda j: np.percentile(dr[:, j], [50, 2.5, 97.5])  # noqa: E731
                rows.append({
                    "anchor": akey, "anchor_label": anc["label"], "region": anc.get("region", "saudi"),
                    "role": anc.get("role", "primary"), "cohort": cohort, "scheme": scheme,
                    "raked_on": "+".join(tg), "n_raked": int(inc.sum()), "draws": B,
                    "obs_g3": np.mean(y[inc] == 2), "pub_g3": g[3] / ng, "pub_n": ng,
                    "rw_g3": np.average(y == 2, weights=w), "pred_g3": np.average(P[:, 2], weights=w),
                    "ess": ev.ess(w),
                    **dict(zip(["rw_g3_med", "rw_g3_lo", "rw_g3_hi"], q(0))),
                    **dict(zip(["pred_g3_med", "pred_g3_lo", "pred_g3_hi"], q(1))),
                    "ess_med": np.median(dr[:, 2]),
                    **dict(zip(["gap_med", "gap_lo", "gap_hi"], np.percentile(dr[:, 3] - dr[:, 0], [50, 2.5, 97.5]))),
                    "p_rw_below_pub": float(np.mean(dr[:, 0] < dr[:, 3]))})
    pd.DataFrame(rows).to_csv(RES / "e7_psa.csv", index=False)
    # pooled published grade-3 share with the S14 series (independent, invasive-only series only)
    pool = []
    elig = {k: v for k, v in anchors.items() if v.get("grade_counts") and v.get("use") != "pooled_sensitivity_only"
            and v.get("pool", True)}
    for lab, sel in [("g3_saudi_s14", lambda v: v.get("region", "saudi") == "saudi"), ("g3_gulf_s14", lambda v: True)]:
        lst = [(k, v["grade_counts"][3], sum(v["grade_counts"].values())) for k, v in elig.items() if sel(v)]
        p, lo, hi, tau2 = ev.dl_pool_logit([e for _, e, _ in lst], [n for _, _, n in lst])
        pool.append({"quantity": lab, "k_studies": len(lst), "n_total": int(sum(n for _, _, n in lst)), "pooled": p,
                     "lo": lo, "hi": hi, "tau2": tau2, "studies": ";".join(k for k, _, _ in lst)})
    pd.DataFrame(pool).to_csv(RES / "e7_pooled_s14.csv", index=False)


# ----------------------------------------------------------------------------- E8
def e8(df):
    log("E8 Ljubljana sensitivity ladder")
    lj = H.ljubljana(ROOT / "data" / "raw").dropna(subset=["grade"])
    feats = ["age", "postmeno", "size_mm", "n_pos", "node_caps"]
    X, y = lj[feats], (lj.grade.to_numpy() - 1).astype(int)
    rows = []
    for name in ["majority", "mlr", "ordinal", "rf", "xgb"]:
        aucs = []
        for r in range(CFG["cv"]["repeats"]):
            P = np.zeros((len(y), 3))
            PR = np.zeros((len(y), 3))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED + r).split(X, y):
                est, _ = fit_tuned(name, X.iloc[tr], y[tr], SEED + r)
                P[te] = est.predict_proba(X.iloc[te])
                PR[te] = prior_of(y[tr])
            aucs.append(ev.metrics(y, P, PR, calib=False))
        a = pd.DataFrame(aucs)
        rows.append({"model": name, "n": len(y), "macro_auc": a.macro_auc.mean(), "macro_auc_sd": a.macro_auc.std(),
                     "macro_f1": a.macro_f1.mean(), "g3_auc": a.g3_auc.mean()})
    pd.DataFrame(rows).to_csv(RES / "e8_ljubljana.csv", index=False)


# ----------------------------------------------------------------------------- E2mi
def e2mi(df):
    """RUNBOOK R4: multiple imputation (m draws, pooled predictions) vs single imputation vs complete case.
    Hyper-parameters are fixed at the modal E2 choice to keep m x folds x repeats tractable."""
    log("E2mi multiple imputation + complete-case sensitivity")
    X, y, _ = xy(df[df.cohort == CFG["dev_cohort"]], H.FEATURES_FULL)
    hp = pd.read_csv(RES / "e2_hyperparams.csv")
    R, K, m = CFG["cv"]["repeats"], CFG["cv"]["outer_folds"], CFG["mi"]["m"]
    from joblib import Parallel, delayed
    rows = []
    for name in CFG["mi"]["models"]:
        h = hp[hp.model == name].drop(columns=["model", "repeat", "fold"]).dropna(axis=1, how="all")
        def _val(v):
            v = yaml.safe_load(v) if isinstance(v, str) else v
            return int(v) if isinstance(v, float) and v.is_integer() else v
        params = {c: _val(h[c].mode().iloc[0]) for c in h.columns}
        clf = M.base_estimator(name, SEED, params)

        def one(r, tr, te):
            est = M.MIClassifier(clf, m=m, seed=SEED + 1000 * r).fit(X.iloc[tr], y[tr])
            return te, est.predict_proba(X.iloc[te]), prior_of(y[tr])

        P = np.zeros((R, len(y), 3))
        PR = np.zeros((R, len(y), 3))
        for r in range(R):
            res = Parallel(n_jobs=4)(delayed(one)(r, tr, te) for tr, te in
                                     StratifiedKFold(K, shuffle=True, random_state=SEED + r).split(X, y))
            for te, p, pr in res:
                P[r, te], PR[r, te] = p, pr
        zs = np.load(RES / f"e2_oof_{name}.npz")
        si, _, dsi = rep_summary(zs["y"], zs["P"], zs["PR"])          # single in-fold imputation (primary)
        mm, _, _ = rep_summary(y, P, PR, ref=(si, dsi))               # paired difference: MI - single
        rows.append({"model": name, "method": f"Multiple imputation (m={m}, pooled predictions)", "n": len(y), **mm,
                     "params": json.dumps({k: str(v) for k, v in params.items()}), "si_macro_auc": si["macro_auc"]})
        np.savez_compressed(RES / f"e2mi_oof_{name}.npz", P=P, PR=PR, y=y)
        # complete-case sensitivity (tuned, same nested design, fewer patients)
        cc = X.notna().all(axis=1).to_numpy()
        Xc, yc = X[cc].reset_index(drop=True), y[cc]
        Pc = np.zeros((R, len(yc), 3))
        PRc = np.zeros((R, len(yc), 3))
        for r in range(R):
            for tr, te in StratifiedKFold(K, shuffle=True, random_state=SEED + r).split(Xc, yc):
                est, _ = fit_tuned(name, Xc.iloc[tr], yc[tr], SEED + r)
                Pc[r, te], PRc[r, te] = est.predict_proba(Xc.iloc[te]), prior_of(yc[tr])
        mc, _, _ = rep_summary(yc, Pc, PRc)
        rows.append({"model": name, "method": "Complete-case analysis", "n": len(yc), **mc})
        rows.append({"model": name, "method": "Single in-fold imputation (primary)", "n": len(y), **si})
        log(f"   {name}: MI {mm['macro_auc']:.3f}  single {si['macro_auc']:.3f}  CC {mc['macro_auc']:.3f} (n={len(yc)})")
    pd.DataFrame(rows).to_csv(RES / "e2mi.csv", index=False)


# ----------------------------------------------------------------------------- E9
def e9(df):
    """RUNBOOK R10: Duke-Breast-Cancer-MRI -- clinical vs DCE-MRI radiomics vs fusion (nested CV in Duke)."""
    log("E9 Duke MRI: clinical, radiomics and fusion models")
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    Xc, y, d = xy(df[df.cohort == "Duke MRI"], H.FEATURES_FULL)
    rad = H.duke_radiomics(ROOT / "data" / "raw").reindex(d.patient_id.to_numpy())
    rad = rad.apply(pd.to_numeric, errors="coerce")
    rad.columns = [f"rad_{i}" for i in range(rad.shape[1])]
    rad.index = Xc.index
    Xf = pd.concat([Xc, rad], axis=1)
    R, K = CFG["radiomics"]["repeats"], CFG["cv"]["outer_folds"]
    grid = {"clf__C": CFG["radiomics"]["C_grid"]}

    def pipe(cols_clin, cols_rad):
        tf = []
        if cols_clin:
            tf.append(("clin", Pipeline([("imp", M._imputer(SEED)), ("sc", StandardScaler())]), cols_clin))
        if cols_rad:
            tf.append(("rad", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), cols_rad))
        return Pipeline([("ct", ColumnTransformer(tf)), ("clf", LogisticRegression(max_iter=5000))])

    designs = {"clinical": (list(Xc.columns), []), "radiomics": ([], list(rad.columns)),
               "fusion": (list(Xc.columns), list(rad.columns))}
    out, rows, ref = {}, [], None
    for lab, (cc, rc) in designs.items():
        P = np.zeros((R, len(y), 3))
        PR = np.zeros((R, len(y), 3))
        for r in range(R):
            for tr, te in StratifiedKFold(K, shuffle=True, random_state=SEED + r).split(Xf, y):
                gs = GridSearchCV(pipe(cc, rc), grid if rc else {"clf__C": [0.01, 0.1, 1, 10]},
                                  cv=StratifiedKFold(3, shuffle=True, random_state=SEED + r),
                                  scoring="neg_log_loss", n_jobs=4).fit(Xf.iloc[tr], y[tr])
                P[r, te], PR[r, te] = gs.predict_proba(Xf.iloc[te]), prior_of(y[tr])
        out[lab] = P
        mm, _, dr = rep_summary(y, P, PR, ref=ref)   # paired difference versus the clinical model
        if lab == "clinical":
            ref = (mm, dr)
        rows.append({"design": lab, "n": len(y), "n_features": len(cc) + len(rc), **mm})
        log(f"   {lab:9s} macroAUC={mm['macro_auc']:.3f}  G3-AUC={mm['g3_auc']:.3f}")
    pd.DataFrame(rows).to_csv(RES / "e9_duke_radiomics.csv", index=False)
    np.savez_compressed(RES / "e9_oof.npz", y=y, **out)


# ----------------------------------------------------------------------------- E10
def e10(df):
    """RUNBOOK R7: minimum sample size for the multinomial development model (Riley 2020 / Pate 2023)."""
    log("E10 sample-size calculation")
    z = np.load(RES / "e2_oof_mlr.npz")
    t, s_ = ev.multinomial_sample_size(z["y"], z["P"].mean(0), CFG["sample_size"]["n_params"],
                                       CFG["sample_size"]["shrinkage"], CFG["sample_size"]["delta"])
    t.to_csv(RES / "e10_sample_size_pairs.csv", index=False)
    s_.update({"n_params": CFG["sample_size"]["n_params"], "met": bool(s_["n_required"] <= s_["n_available"])})
    json.dump(s_, open(RES / "sample_size.json", "w"), indent=2)
    log(f"   required n = {s_['n_required']:.0f}; available {s_['n_available']}")


# ----------------------------------------------------------------------------- E11
def e11(df):
    """S4: the fitted models, published. Multinomial LR and the proportional-odds model are tuned and
    fitted on all METABRIC patients exactly as the frozen external-validation models of E3 (in-pipeline
    imputation, tuned penalty); coefficients are exported on the original predictor scale with
    bootstrap 95% CIs (patients resampled, whole pipeline refitted at the tuned penalty)."""
    log("E11 fitted LR coefficients (original scale, bootstrap CIs) + worked example")
    from joblib import Parallel, delayed
    dev = df[df.cohort == CFG["dev_cohort"]]
    B = CFG["bootstrap"]
    tabs, info = [], {}
    ex = CFG["worked_example"]
    for fs, feats in [("full", H.FEATURES_FULL), ("core", H.FEATURES_CORE)]:
        X, y, _ = xy(dev, feats)
        cols = list(X.columns)
        Xex = M.design(pd.DataFrame([ex]), feats)
        for name in ["mlr", "ordinal"]:
            est, bp = fit_tuned(name, X, y, SEED, inner=5)
            tab = M.coef_table(est, cols)

            def one(b, est=est, X=X, y=y, cols=cols):
                i = np.random.default_rng([SEED, b]).integers(0, len(y), len(y))
                return M.coef_table(clone(est).fit(X.iloc[i], y[i]), cols).coefficient.to_numpy()

            bs = np.array(Parallel(n_jobs=4)(delayed(one)(b) for b in range(B)))
            tab["lo"], tab["hi"] = np.percentile(bs, [2.5, 97.5], axis=0)
            tab.insert(0, "model", name)
            tab.insert(0, "features", fs)
            tabs.append(tab)
            pex = M.predict_from_table(tab, Xex)[0]
            assert np.allclose(pex, est.predict_proba(Xex)[0], atol=1e-6)
            info[f"{fs}|{name}"] = {"params": {k: str(v) for k, v in bp.items()}, "n": int(len(y)),
                                    "train_prevalence": prior_of(y).tolist(), "terms": cols,
                                    "example_p": pex.tolist()}
            log(f"   {fs:4s} {name:7s} example P(G1,G2,G3) = {np.round(pex, 3)}")
    pd.concat(tabs).to_csv(RES / "e11_lr_coefficients.csv", index=False)
    json.dump({"worked_example": ex, "models": info, "bootstrap": B,
               "note": "P(G_k) = softmax(intercept_k + x.b_k) for mlr; P(grade<=k) = expit(cut_k - x.b) for ordinal; "
                       "predictors on their original scale; histology dummies vs ductal/NST."},
              open(RES / "e11_model.json", "w"), indent=2)


# ----------------------------------------------------------------------------- E12
def _utility_frame(df):
    """METABRIC patients with grade, complete grade predictors, tumour size, node count and BCSS."""
    d = df[(df.cohort == CFG["dev_cohort"]) & df.grade.notna()].copy()
    need = H.FEATURES_FULL + ["size_mm", "nodes_pos", "os_months", "bcss_event"]
    d = d[d[need].notna().all(axis=1) & (d.os_months > 0)].reset_index(drop=True)
    return d


def _utility_data(d):
    from bcgrade import survival as S, utility as U
    Xg = M.design(d, H.FEATURES_FULL).to_numpy(float)
    t, e = d.os_months.to_numpy(float), d.bcss_event.to_numpy(float)
    return {"grade": d.grade.to_numpy().astype(int), "Xg": Xg,
            "Xo": np.column_stack([d.size_mm / 10, U.node_stage(d.nodes_pos)]),
            "time": t, "event": e, "cumhaz": S.nelson_aalen(t, e), "age": d.age.to_numpy(float),
            "er": d.er.to_numpy(float), "her2": d.her2.to_numpy(float), "size_mm": d.size_mm.to_numpy(float),
            "nodes_pos": d.nodes_pos.to_numpy(float)}


def _modal_C():
    hp = pd.read_csv(RES / "e2_hyperparams.csv")
    return float(hp[hp.model == "mlr"]["clf__C"].astype(float).mode().iloc[0])


def e12(df):
    """S11: utility demonstration -- masked-grade imputation in METABRIC and a Cox model of BCSS."""
    log("E12 utility: masked-grade imputation and breast-cancer-specific survival (METABRIC)")
    from joblib import Parallel, delayed
    from bcgrade import utility as U
    cfg = CFG["utility"]
    d = _utility_frame(df)
    D = _utility_data(d)
    C = _modal_C()
    full = U.full_data(D)
    terms = ["g2_vs_g1", "g3_vs_g1"]
    scen = [("mcar", r, {}) for r in cfg["mcar_rates"]] + [("mar", cfg["mar"]["rate"], cfg["mar"]),
                                                          ("mnar", cfg["mnar"]["rate"], cfg["mnar"])]
    rows, reps = [], cfg["reps"]
    for si, (mech, rate, pars) in enumerate(scen):
        res = Parallel(n_jobs=4)(delayed(U.one_rep)(D, mech, rate, pars, cfg["m"], C, [SEED, si, r])
                                 for r in range(reps))
        for meth in U.METHODS:
            if meth == "full":
                for j, t in enumerate(terms):
                    rows.append({"mechanism": mech, "rate": rate, "method": meth, "term": t, "reps": reps,
                                 "n": len(d), "events": int(D["event"].sum()), "mean_loghr": full["b"][j],
                                 "bias": 0.0, "mean_se": full["se"][j], "c_index": full["c"]})
                continue
            b = np.array([r[meth]["b"] for r in res])
            lo = np.array([r[meth]["lo"] for r in res])
            hi = np.array([r[meth]["hi"] for r in res])
            se = np.array([r[meth]["se"] for r in res])
            cc = np.array([r[meth]["c"] for r in res])
            ag = np.array([[r[meth]["npi_agree"], r[meth]["npi_kappa"]] for r in res], float)
            for j, t in enumerate(terms):
                err = b[:, j] - full["b"][j]
                cov = (lo[:, j] <= full["b"][j]) & (full["b"][j] <= hi[:, j])
                rows.append({"mechanism": mech, "rate": rate, "method": meth, "term": t, "reps": reps,
                             "n": float(np.mean([r[meth]["n"] for r in res])), "events": int(D["event"].sum()),
                             "mean_loghr": b[:, j].mean(), "bias": err.mean(), "bias_mcse": err.std(ddof=1) / np.sqrt(reps),
                             "emp_se": b[:, j].std(ddof=1), "mean_se": se[:, j].mean(),
                             "rmse": np.sqrt(np.mean(err ** 2)), "coverage": cov.mean(),
                             "coverage_mcse": np.sqrt(cov.mean() * (1 - cov.mean()) / reps),
                             "se_ratio": se[:, j].mean() / full["se"][j],
                             "c_index": cc.mean(), "c_mcse": cc.std(ddof=1) / np.sqrt(reps),
                             "npi_agree": np.nanmean(ag[:, 0]) if np.isfinite(ag[:, 0]).any() else np.nan,
                             "npi_agree_mcse": np.nanstd(ag[:, 0], ddof=1) / np.sqrt(reps) if np.isfinite(ag[:, 0]).any() else np.nan,
                             "npi_kappa": np.nanmean(ag[:, 1]) if np.isfinite(ag[:, 1]).any() else np.nan,
                             "npi_kappa_mcse": np.nanstd(ag[:, 1], ddof=1) / np.sqrt(reps) if np.isfinite(ag[:, 1]).any() else np.nan})
        log(f"   {mech} {rate:.0%} done")
    pd.DataFrame(rows).to_csv(RES / "e12_imputation.csv", index=False)
    json.dump({"n": len(d), "events": int(D["event"].sum()), "reps": reps, "m": cfg["m"], "C": C,
               "median_followup_months": float(np.median(D["time"])),
               "grade_share": prior_of(D["grade"] - 1).tolist(),
               "full_loghr": full["b"].tolist(), "full_se": full["se"].tolist(), "full_c": full["c"]},
              open(RES / "e12_info.json", "w"), indent=2)


# ----------------------------------------------------------------------------- E13
def e13(df):
    """S12 (exploratory): re-stratifying histological grade 2 by the model's out-of-fold P(grade 3).
    Pre-specified cut: P(grade 3) at or above the METABRIC grade-3 prevalence; tertiles as sensitivity."""
    log("E13 grade-2 re-stratification and BCSS (exploratory)")
    from bcgrade import survival as S, utility as U
    _, y, d = xy(df[df.cohort == CFG["dev_cohort"]], H.FEATURES_FULL)
    z = np.load(RES / "e2_oof_mlr.npz")
    assert np.array_equal(z["y"], y)
    p3 = z["P"].mean(0)[:, 2]
    prev3 = float(np.mean(y == 2))
    ok = ((y == 1) & d[["os_months", "bcss_event", "size_mm", "nodes_pos", "age", "er", "her2"]].notna().all(axis=1).to_numpy()
          & (d.os_months > 0).to_numpy())
    g = d[ok].reset_index(drop=True)
    p = p3[ok]
    t, e = g.os_months.to_numpy(float), g.bcss_event.to_numpy(float)
    npi_part = np.column_stack([g.size_mm / 10, U.node_stage(g.nodes_pos)])
    clin = np.column_stack([g.age / 10, g.size_mm / 10, U.node_stage(g.nodes_pos), g.er, g.her2])
    high = (p >= prev3).astype(float)
    ter = np.digitize(p, np.quantile(p, [1 / 3, 2 / 3]))
    rows = []

    def add(label, x, adj, adj_label, k=1):
        X = np.column_stack([x] + ([adj] if adj is not None else []))
        b, se, _ = S.cox_fit(t, e, X)
        for j in range(k):
            rows.append({"contrast": label if k == 1 else f"{label} ({['middle', 'top'][j]} vs bottom)",
                         "adjustment": adj_label, "n": len(t), "events": int(e.sum()),
                         "hr": np.exp(b[j]), "lo": np.exp(b[j] - 1.96 * se[j]), "hi": np.exp(b[j] + 1.96 * se[j]),
                         "p": float(2 * (1 - __import__("scipy.stats").stats.norm.cdf(abs(b[j] / se[j]))))})

    for adj, lab in [(None, "unadjusted"), (npi_part, "tumour size + node stage (NPI components other than grade)"),
                     (clin, "age, tumour size, node stage, ER, HER2")]:
        add("High vs low predicted P(grade 3)", high, adj, lab)
        add("Tertile of P(grade 3)", np.column_stack([(ter == 1), (ter == 2)]).astype(float), adj, lab, k=2)
        add("Per 0.10 higher P(grade 3)", p * 10, adj, lab)
    pd.DataFrame(rows).to_csv(RES / "e13_grade2.csv", index=False)
    km = []
    for lab, m in [("low", high == 0), ("high", high == 1)]:
        ut, sv, nr = S.kaplan_meier(t[m], e[m])
        km.append(pd.DataFrame({"group": lab, "time": ut, "surv": sv, "n_risk": nr}))
    # reference curves: histological grade 1 and 3 in the same cohort
    for lab, k in [("grade1", 0), ("grade3", 2)]:
        m = (y == k) & d[["os_months", "bcss_event"]].notna().all(axis=1).to_numpy() & (d.os_months > 0).to_numpy()
        ut, sv, nr = S.kaplan_meier(d.os_months.to_numpy(float)[m], d.bcss_event.to_numpy(float)[m])
        km.append(pd.DataFrame({"group": lab, "time": ut, "surv": sv, "n_risk": nr}))
    km = pd.concat(km)
    km.to_csv(RES / "e13_km.csv", index=False)
    s10 = {gname: float(gg[gg.time <= 120].surv.iloc[-1]) for gname, gg in km.groupby("group")}
    json.dump({"n": int(len(t)), "events": int(e.sum()), "cut": prev3, "n_high": int(high.sum()),
               "events_high": int(e[high == 1].sum()), "events_low": int(e[high == 0].sum()),
               "bcss10": s10}, open(RES / "e13_info.json", "w"), indent=2)


# ----------------------------------------------------------------------------- E14
def e14(df):
    """S13: pooled development (METABRIC + MSK-2018 + Duke; full set) with cohort-specific intercepts and
    internal-external cross-validation (IECV: leave one cohort out). A held-out cohort is predicted at
    the patient-weighted average of the training-cohort intercepts. Also: Riley/Pate sample size for
    the pooled data and the pooled model's coefficients."""
    log("E14 pooled development with internal-external cross-validation")
    cohorts = CFG["pooled_dev"]
    pool = df[df.cohort.isin(cohorts) & df.grade.notna()].reset_index(drop=True)
    X, y, d = xy(pool, H.FEATURES_FULL)
    coh = d.cohort.to_numpy()
    preds = np.load(RES / "e3_preds.npz")
    prior_dev = prior_of(y[coh == CFG["dev_cohort"]])
    rows = []

    def with_cohort(Xa, ca, train_cohorts, means=None):
        Xa = Xa.copy()
        for c in train_cohorts:
            Xa[f"cohort_{c}"] = (ca == c).astype(float) if means is None else means[c]
        return Xa

    store = {}
    for held in cohorts:
        trc = [c for c in cohorts if c != held]
        tr, te = coh != held, coh == held
        Xtr = with_cohort(X[tr], coh[tr], trc)
        est, bp = fit_tuned("mlr", Xtr, y[tr], SEED, inner=5)
        Xte = with_cohort(X[te], coh[te], trc, means={c: float(np.mean(coh[tr] == c)) for c in trc})
        P = est.predict_proba(Xte)
        prior = prior_of(y[tr])
        m = ev.metrics(y[te], P, prior)
        m.update(ev.bootstrap_with_se(y[te], P, prior, B=CFG["bootstrap"], seed=SEED))
        m["g3_cal_int_se"] = ev.cal_intercept_se((y[te] == 2).astype(int), P[:, 2])[1]
        row = {"design": "IECV pooled (cohort intercepts)", "target": held, "n": int(te.sum()),
               "n_train": int(tr.sum()), "train": "+".join(trc), **m}
        key = f"full|mlr|{held}"
        if key in preds:
            a = preds[key]
            assert np.array_equal(a[:, 0].astype(int), y[te])
            add_delta(row, y[te], P, a[:, 1:])
            m0 = ev.metrics(y[te], a[:, 1:], prior_dev)
            m0.update(ev.bootstrap_with_se(y[te], a[:, 1:], prior_dev, B=CFG["bootstrap"], seed=SEED))
            rows.append({"design": "METABRIC only (frozen)", "target": held, "n": int(te.sum()),
                         "n_train": int((coh == CFG["dev_cohort"]).sum()), "train": CFG["dev_cohort"], **m0})
        rows.append(row)
        store[held] = np.concatenate([y[te][:, None], P], 1)
        log(f"   held-out {held:9s} macroAUC={m['macro_auc']:.3f}  G3 cal. intercept={m['g3_cal_int']:+.2f}")
    pd.DataFrame(rows).to_csv(RES / "e14_iecv.csv", index=False)
    np.savez_compressed(RES / "e14_preds.npz", **store)
    # meta-analysis of the IECV estimates across the three held-out cohorts
    g = pd.DataFrame(rows)
    g = g[g.design.str.startswith("IECV")]
    meta = []
    for q in ev.AUC_KEYS:
        r = ev.reml_meta(ev.logit(g[q]), g[f"{q}_lse"])
        meta.append({"quantity": q, "k": r["k"], **{a: float(ev.expit(r[b])) for a, b in
                                                    [("est", "mu"), ("lo", "lo"), ("hi", "hi"), ("pi_lo", "pi_lo"), ("pi_hi", "pi_hi")]},
                     "tau2": r["tau2"]})
    r = ev.reml_meta(g.g3_cal_int, g.g3_cal_int_se)
    meta.append({"quantity": "g3_cal_int", "k": r["k"], "est": r["mu"], "lo": r["lo"], "hi": r["hi"],
                 "pi_lo": r["pi_lo"], "pi_hi": r["pi_hi"], "tau2": r["tau2"]})
    pd.DataFrame(meta).to_csv(RES / "e14_meta.csv", index=False)
    # pooled model on all three cohorts: out-of-fold predictions for the sample-size calculation, coefficients
    Xall = with_cohort(X, coh, cohorts[1:])  # reference cohort = the development cohort
    Poof = np.zeros((len(y), 3))
    for tr, te in StratifiedKFold(CFG["cv"]["outer_folds"], shuffle=True, random_state=SEED).split(Xall, y):
        est, _ = fit_tuned("mlr", Xall.iloc[tr], y[tr], SEED)
        Poof[te] = est.predict_proba(Xall.iloc[te])
    npar = CFG["sample_size"]["n_params"] + len(cohorts) - 1
    t, s_ = ev.multinomial_sample_size(y, Poof, npar, CFG["sample_size"]["shrinkage"], CFG["sample_size"]["delta"])
    t.to_csv(RES / "e14_sample_size_pairs.csv", index=False)
    s_.update({"n_params": npar, "met": bool(s_["n_required"] <= s_["n_available"]),
               "cohorts": cohorts, "n_by_cohort": {c: int((coh == c).sum()) for c in cohorts}})
    json.dump(s_, open(RES / "sample_size_pooled.json", "w"), indent=2)
    est, bp = fit_tuned("mlr", Xall, y, SEED, inner=5)
    M.coef_table(est, list(Xall.columns)).to_csv(RES / "e14_pooled_coefficients.csv", index=False)
    log(f"   pooled n = {len(y)}; required n = {s_['n_required']:.0f} ({'met' if s_['met'] else 'not met'})")


STAGES = {"e1": e1, "e2": e2, "e2s": e2s, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7, "e7s": e7s, "e8": e8, "e2mi": e2mi, "e9": e9, "e2opt": e2opt,
          "e10": e10, "e11": e11, "e12": e12, "e13": e13, "e14": e14}

if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if which == ["all"]:
        which = [k for k in STAGES if k not in ("e2s", "e2opt")]
    df = load()
    t0 = time.time()
    for s in which:
        STAGES[s](df)
    json.dump({"stages": which, "seconds": round(time.time() - t0), "seed": SEED,
               "versions": {m: __import__(m).__version__ for m in
                            ["numpy", "pandas", "sklearn", "xgboost", "lightgbm", "shap", "scipy", "statsmodels",
                             "imblearn"]}},
              open(RES / f"run_{'_'.join(which)}.json", "w"), indent=2)
    log("done")
