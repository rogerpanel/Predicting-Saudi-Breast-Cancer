#!/usr/bin/env python3
"""Grade-probability calculator for the published multinomial logistic regression (S4).

Reads the coefficients written by ``experiments/run.py e11`` (results/e11_lr_coefficients.csv) and
returns P(grade 1), P(grade 2), P(grade 3) for one patient. With a local grade distribution it also
returns intercept-updated probabilities (log(local_k / METABRIC_k) added to each grade's intercept).

    python tools/calculator.py --age 45 --postmeno 0 --er 0 --pr 0 --her2 1 --histo idc --t-cat 2 --n-pos 1
    python tools/calculator.py ... --local-prev 0.09 0.54 0.37     # local shares of grade 1, 2, 3
    python tools/calculator.py ... --local-g3 0.37                 # only the local grade-3 share
    python tools/calculator.py --features core --age 45 --er 0 --pr 0 --her2 1 --histo idc

This is a research tool for imputation, quality assurance and benchmarking. It does not replace
histological grading and must not be used for individual treatment decisions. All inputs are required
(the published pipeline imputes missing predictors; this calculator does not)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bcgrade import models as M  # noqa: E402
from bcgrade.harmonise import FEATURES_CORE, FEATURES_FULL  # noqa: E402


def predict(patient: dict, features: str = "full", local_prev=None, model: str = "mlr"):
    tab = pd.read_csv(ROOT / "results" / "e11_lr_coefficients.csv")
    info = json.load(open(ROOT / "results" / "e11_model.json"))["models"][f"{features}|{model}"]
    feats = FEATURES_FULL if features == "full" else FEATURES_CORE
    missing = [f for f in feats if patient.get(f) is None]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")
    X = M.design(pd.DataFrame([patient]), feats)
    p = M.predict_from_table(tab[(tab.features == features) & (tab.model == model)], X)[0]
    out = {"metabric_scale": p.tolist(), "train_prevalence": info["train_prevalence"]}
    if local_prev is not None:
        out["local_prevalence"] = list(local_prev)
        out["intercept_updated"] = M.prior_shift(p, info["train_prevalence"], local_prev)[0].tolist()
    return out


def local_from_g3(g3, train_prev):
    """Only the local grade-3 share is known: grades 1 and 2 keep their METABRIC ratio."""
    rest = (1 - g3) / (train_prev[0] + train_prev[1])
    return [train_prev[0] * rest, train_prev[1] * rest, g3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=["full", "core"], default="full")
    ap.add_argument("--age", type=float, required=True, help="age at diagnosis, years")
    ap.add_argument("--postmeno", type=float, choices=[0, 1], help="post-menopausal (1) or not (0)")
    ap.add_argument("--er", type=float, choices=[0, 1], required=True)
    ap.add_argument("--pr", type=float, choices=[0, 1], required=True)
    ap.add_argument("--her2", type=float, choices=[0, 1], required=True)
    ap.add_argument("--histo", choices=["idc", "ilc", "mixed", "other"], required=True,
                    help="ductal/NST, lobular, mixed ductal-lobular, other special type")
    ap.add_argument("--t-cat", dest="t_cat", type=float, choices=[1, 2, 3], help="1: <=20 mm, 2: 21-50 mm, 3: T3/T4")
    ap.add_argument("--n-pos", dest="n_pos", type=float, choices=[0, 1], help="any positive regional node")
    ap.add_argument("--local-prev", type=float, nargs=3, metavar=("G1", "G2", "G3"))
    ap.add_argument("--local-g3", type=float)
    a = ap.parse_args()
    patient = {k: getattr(a, k) for k in ["age", "postmeno", "er", "pr", "her2", "histo", "t_cat", "n_pos"]}
    local = a.local_prev
    if local is None and a.local_g3 is not None:
        info = json.load(open(ROOT / "results" / "e11_model.json"))["models"][f"{a.features}|mlr"]
        local = local_from_g3(a.local_g3, info["train_prevalence"])
    if local is not None and abs(sum(local) - 1) > 1e-6:
        raise SystemExit("local grade shares must sum to 1")
    r = predict(patient, a.features, local)
    fmt = lambda p: "  ".join(f"G{k+1} {100*v:5.1f}%" for k, v in enumerate(p))  # noqa: E731
    print("METABRIC scale      :", fmt(r["metabric_scale"]))
    if "intercept_updated" in r:
        print("Intercept-updated   :", fmt(r["intercept_updated"]), "  (local grade mix", fmt(r["local_prevalence"]) + ")")


if __name__ == "__main__":
    main()
