"""Small survival toolkit for the utility analyses (S11-S12): Cox regression, Harrell's C,
Nelson-Aalen, Kaplan-Meier and Rubin's rules. Survival outcomes are used only as outcomes of these
analyses (and inside the outcome-aware imputation arm); they are never predictors of grade in the
prediction models (CLAUDE.md rule 3)."""
from __future__ import annotations

import numpy as np


def cox_fit(time, event, X, max_iter=50, tol=1e-9):
    """Cox proportional-hazards model by Newton-Raphson (Breslow ties).
    Returns (beta, se, loglik). X: (n, p) numeric without intercept."""
    time, event, X = np.asarray(time, float), np.asarray(event, float), np.asarray(X, float)
    o = np.argsort(-time, kind="stable")
    t, d, Z = time[o], event[o], X[o]
    mu = Z.mean(0)
    Z = Z - mu
    n, p = Z.shape
    # index of the last row sharing each row's time (risk set = everyone with time >= t_i)
    last = np.searchsorted(-t, -t, side="right") - 1
    ZZ = Z[:, :, None] * Z[:, None, :]
    beta = np.zeros(p)
    ll_old = -np.inf
    for _ in range(max_iter):
        r = np.exp(Z @ beta)
        S0 = np.cumsum(r)[last]
        S1 = np.cumsum(r[:, None] * Z, axis=0)[last]
        S2 = np.cumsum(r[:, None, None] * ZZ, axis=0)[last]
        ll = np.sum(d * (Z @ beta - np.log(S0)))
        m = S1 / S0[:, None]
        g = (d[:, None] * (Z - m)).sum(0)
        H = (d[:, None, None] * (S2 / S0[:, None, None] - m[:, :, None] * m[:, None, :])).sum(0)
        step = np.linalg.solve(H, g)
        beta = beta + step
        if abs(ll - ll_old) < tol and np.abs(step).max() < 1e-7:
            break
        ll_old = ll
    r = np.exp(Z @ beta)
    S0 = np.cumsum(r)[last]
    S1 = np.cumsum(r[:, None] * Z, axis=0)[last]
    S2 = np.cumsum(r[:, None, None] * ZZ, axis=0)[last]
    m = S1 / S0[:, None]
    H = (d[:, None, None] * (S2 / S0[:, None, None] - m[:, :, None] * m[:, None, :])).sum(0)
    ll = np.sum(d * (Z @ beta - np.log(S0)))
    return beta, np.sqrt(np.diag(np.linalg.inv(H))), float(ll)


def concordance(time, event, score):
    """Harrell's C: among comparable pairs (the earlier time is an event), the share in which the
    earlier failure has the higher risk score; score ties count one half."""
    time, event, score = np.asarray(time, float), np.asarray(event).astype(bool), np.asarray(score, float)
    ti, si = time[event], score[event]
    comp = ti[:, None] < time[None, :]
    conc = (si[:, None] > score[None, :]) & comp
    tied = (si[:, None] == score[None, :]) & comp
    return float((conc.sum() + 0.5 * tied.sum()) / comp.sum())


def nelson_aalen(time, event):
    """Nelson-Aalen cumulative hazard evaluated at each subject's own time."""
    time, event = np.asarray(time, float), np.asarray(event, float)
    ut = np.unique(time)
    d = np.array([event[time == u].sum() for u in ut])
    nrisk = np.array([(time >= u).sum() for u in ut])
    H = np.cumsum(d / nrisk)
    return H[np.searchsorted(ut, time)]


def kaplan_meier(time, event):
    """Kaplan-Meier estimate: (event times, survival, number at risk)."""
    time, event = np.asarray(time, float), np.asarray(event, float)
    ut = np.unique(time[event == 1])
    nrisk = np.array([(time >= u).sum() for u in ut])
    d = np.array([event[time == u].sum() for u in ut])
    return ut, np.cumprod(1 - d / nrisk), nrisk


def rubin(est, var):
    """Rubin's rules. est, var: (m, p). Returns (pooled estimate, total SE, lower, upper) with the
    Barnard-Rubin-free classic t reference distribution."""
    from scipy import stats
    est, var = np.atleast_2d(est), np.atleast_2d(var)
    m = est.shape[0]
    q = est.mean(0)
    W = var.mean(0)
    Bv = est.var(0, ddof=1) if m > 1 else np.zeros_like(q)
    T = W + (1 + 1 / m) * Bv
    with np.errstate(divide="ignore", invalid="ignore"):
        df = np.where(Bv > 0, (m - 1) * (1 + W / ((1 + 1 / m) * Bv)) ** 2, 1e9)
    t = stats.t.ppf(0.975, np.clip(df, 1, 1e9))
    se = np.sqrt(T)
    return q, se, q - t * se, q + t * se
