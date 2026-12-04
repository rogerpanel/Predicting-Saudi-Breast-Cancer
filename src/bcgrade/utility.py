"""Utility demonstration (S11): how should a missing grade be handled in a survival analysis?

Grade is masked in a cohort where it is known, and a Cox model of breast-cancer-specific survival
(age, tumour size, node stage, ER, HER2, grade) is re-estimated under six strategies. The grade
model's predictors never include survival; only the outcome-aware imputation arm (f) uses the event
indicator and the Nelson-Aalen cumulative hazard, as recommended for imputing covariates of a Cox
model (White & Royston 2009)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .survival import concordance, cox_fit, rubin

METHODS = ["full", "cc", "assume_g2", "lr_single", "lr_mi", "mi_outcome"]
METHOD_LABELS = {"full": "Full data (grade known)", "cc": "Complete-case analysis",
                 "assume_g2": "Assume grade 2", "lr_single": "LR, single imputation (most probable grade)",
                 "lr_mi": "LR, multiple imputation (no outcome)",
                 "mi_outcome": "Multiple imputation with outcome (event + Nelson--Aalen)"}


def node_stage(nodes_pos):
    """Nottingham Prognostic Index node stage: 1 = no positive node, 2 = 1-3, 3 = 4 or more."""
    k = np.asarray(nodes_pos, float)
    return np.where(k == 0, 1.0, np.where(k <= 3, 2.0, 3.0))


def npi_group(size_mm, nodes_pos, grade):
    """NPI = 0.2 x size (cm) + node stage + grade; groups 0 = good (<=3.4), 1 = moderate (<=5.4), 2 = poor."""
    npi = 0.2 * np.asarray(size_mm, float) / 10 + node_stage(nodes_pos) + np.asarray(grade, float)
    return np.digitize(npi, [3.4, 5.4], right=True)


def cox_design(d, grade):
    """Columns: age (per 10 y), size (cm), node stage, ER, HER2, grade 2 vs 1, grade 3 vs 1."""
    return np.column_stack([d["age"] / 10, d["size_mm"] / 10, node_stage(d["nodes_pos"]), d["er"], d["her2"],
                            (grade == 2).astype(float), (grade == 3).astype(float)])


def mask_probability(d, mech, rate, pars):
    """Per-patient probability that grade is masked, with overall share ``rate``.
    mcar: constant. mar: depends on observed age and ER. mnar: depends on the (masked) grade itself."""
    n = len(d["grade"])
    if mech == "mcar":
        return np.full(n, rate)
    if mech == "mar":
        z = (d["age"] - d["age"].mean()) / d["age"].std()
        lin = pars["age_sd"] * z + pars["er"] * d["er"]
    elif mech == "mnar":
        lin = pars["g1"] * (d["grade"] == 1) + pars["g2"] * (d["grade"] == 2)
    else:
        raise ValueError(mech)
    a = brentq(lambda a: (1 / (1 + np.exp(-(a + lin)))).mean() - rate, -20, 20)
    return 1 / (1 + np.exp(-(a + lin)))


def _draw(P, rng):
    u = rng.random(len(P))
    return 1 + (u[:, None] > np.cumsum(P, axis=1)[:, :-1]).sum(1)


def _boot_fit(X, g, C, rng):
    """Multinomial LR fitted to a bootstrap sample of the observed patients (approximately proper
    imputation: the draw reflects uncertainty in the imputation model's parameters)."""
    for _ in range(20):
        i = rng.integers(0, len(g), len(g))
        if len(np.unique(g[i])) == 3:
            break
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[i], g[i])


def _analyse(d, grade, rows=None):
    X = cox_design(d, grade)
    t, e = d["time"], d["event"]
    if rows is not None:
        X, t, e = X[rows], t[rows], e[rows]
    b, se, _ = cox_fit(t, e, X)
    return b[-2:], se[-2:], concordance(t, e, X @ b)


def _npi_agree(d, grade_imp, miss):
    true = npi_group(d["size_mm"][miss], d["nodes_pos"][miss], d["grade"][miss])
    imp = npi_group(d["size_mm"][miss], d["nodes_pos"][miss], grade_imp[miss])
    k = cohen_kappa_score(true, imp, weights="quadratic", labels=[0, 1, 2]) if len(np.unique(true)) > 1 else np.nan
    return float(np.mean(true == imp)), float(k)


def full_data(d):
    b, se, c = _analyse(d, d["grade"])
    return {"b": b, "se": se, "c": c}


def one_rep(d, mech, rate, pars, m, C, seed):
    """One masking repetition. d: dict of arrays (grade in 1..3, Xg = grade-model design matrix,
    Xo = extra columns for the outcome-aware arm, time, event, cumhaz, ...). Returns
    {method: {b, se, lo, hi, c, npi_agree, npi_kappa, n}} for the two grade log hazard ratios."""
    rng = np.random.default_rng(seed)
    g = d["grade"]
    miss = rng.random(len(g)) < mask_probability(d, mech, rate, pars)
    obs = ~miss
    out = {}

    def pack(b, se, c, lo=None, hi=None, agree=(np.nan, np.nan), n=len(g)):
        lo = b - 1.96 * se if lo is None else lo
        hi = b + 1.96 * se if hi is None else hi
        return {"b": b, "se": se, "lo": lo, "hi": hi, "c": c, "npi_agree": agree[0], "npi_kappa": agree[1], "n": n}

    out["cc"] = pack(*_analyse(d, g, rows=obs), n=int(obs.sum()))
    g2 = np.where(miss, 2, g)
    out["assume_g2"] = pack(*_analyse(d, g2), agree=_npi_agree(d, g2, miss))
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(d["Xg"][obs], g[obs])
    gs = g.copy()
    gs[miss] = lr.classes_[lr.predict_proba(d["Xg"][miss]).argmax(1)]
    out["lr_single"] = pack(*_analyse(d, gs), agree=_npi_agree(d, gs, miss))
    Xf = np.column_stack([d["Xg"], d["Xo"], d["event"], d["cumhaz"]])
    for key, X in [("lr_mi", d["Xg"]), ("mi_outcome", Xf)]:
        bs, vs, cs, ag = [], [], [], []
        for _ in range(m):
            fit = _boot_fit(X[obs], g[obs], C, rng)
            gi = g.copy()
            gi[miss] = _draw(fit.predict_proba(X[miss]), rng)
            b, se, c = _analyse(d, gi)
            bs.append(b), vs.append(se ** 2), cs.append(c), ag.append(_npi_agree(d, gi, miss))
        q, se, lo, hi = rubin(np.array(bs), np.array(vs))
        out[key] = pack(q, se, float(np.mean(cs)), lo, hi, agree=tuple(np.nanmean(np.array(ag), axis=0)))
    return out
