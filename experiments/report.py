#!/usr/bin/env python3
"""Turn results/ into LaTeX tables, figures and number macros under paper/generated/.
Every number quoted in the manuscript comes from here, so re-running the pipeline updates the paper."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
import json  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "generated"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "src"))
from bcgrade.models import LABELS  # noqa: E402

# palette (validated reference instance; see dataviz skill palette.md)
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = ["#b9d3f2", "#5d98de", "#174f94"]  # grade I -> III (one hue, light -> dark)
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "pdf.fonttype": 42, "figure.dpi": 200})

MACROS: dict[str, str] = {}


def mac(name, val, fmt="{:.2f}"):
    MACROS[name] = fmt.format(val) if not isinstance(val, str) else val


def pct(x):
    return "--" if pd.isna(x) else f"{100 * x:.1f}"


def ci(m, lo, hi, d=3):
    return f"{m:.{d}f} ({lo:.{d}f}--{hi:.{d}f})"


def save_tab(name, body):
    (OUT / f"{name}.tex").write_text(body)


PGF = OUT / "data"
PGF.mkdir(exist_ok=True)


def pgf(name, df):
    """Data for the native pgfplots figures in paper/figures/ (comma-separated, no index)."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.replace(";", ",")
    df.to_csv(PGF / f"{name}.csv", index=False, sep=";", float_format="%.5g", na_rep="nan")


def savefig(fig, name):
    # no creation date in the PDF, so that re-running the report leaves unchanged figures byte-identical
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=160)
    plt.close(fig)


anchors = yaml.safe_load(open(ROOT / "configs" / "anchors.yaml"))
SA = anchors["saudi_kussaibi2021"]
SB = anchors["saudi_durrani2025"]

# ------------------------------------------------------------------ Table 1: cohorts vs Saudi anchor
coh = pd.read_csv(RES / "e1_cohorts.csv")
flow = pd.read_csv(RES / "e1_flow.csv")
order = ["METABRIC", "MSK-2018", "Duke MRI", "MBCproject", "Sanger", "Broad (MX/VN)", "BCCRC (TNBC)", "TCGA-BRCA"]
coh = coh.set_index("cohort").loc[order]
cols = list(coh.index) + ["Saudi (KFUH)", "Saudi (KFMC)"]
sa = {"n": SA["n"], "age_median": SA["median_age"], "er": SA["er_pos"], "pr": SA["pr_pos"], "her2": SA["her2_pos"],
      "g1": SA["grade"][1], "g2": SA["grade"][2], "g3": SA["grade"][3], "idc": SA["histology"]["idc"],
      "ilc": SA["histology"]["ilc"], "other": SA["histology"]["other"]}
sb = {"n": sum(SB["grade_counts"].values()), "g1": SB["grade"][1], "g2": SB["grade"][2], "g3": SB["grade"][3],
      "er": SB["er_pos"], "pr": SB["pr_pos"], "her2": SB["her2_pos"], "le50": SB["age_le50"]}
rows = [("Patients analysed, $n$", lambda c: f"{int(coh.loc[c, 'n'])}", f"{sa['n']}"),
        ("Age, median (IQR), y", lambda c: f"{coh.loc[c, 'age_median']:.0f} ({coh.loc[c, 'age_q1']:.0f}--{coh.loc[c, 'age_q3']:.0f})",
         f"{sa['age_median']}"),
        ("Age $\\le$ 50 y, \\%", lambda c: pct(coh.loc[c, "age_le50"]), "--"),
        ("Grade 1, \\%", lambda c: pct(coh.loc[c, "g1"]), pct(sa["g1"])),
        ("Grade 2, \\%", lambda c: pct(coh.loc[c, "g2"]), pct(sa["g2"])),
        ("Grade 3, \\%", lambda c: pct(coh.loc[c, "g3"]), pct(sa["g3"])),
        ("IDC / NST, \\%", lambda c: pct(coh.loc[c, "idc"]), pct(sa["idc"])),
        ("ILC, \\%", lambda c: pct(coh.loc[c, "ilc"]), pct(sa["ilc"])),
        ("Mixed ductal--lobular, \\%", lambda c: pct(coh.loc[c, "mixed"]), "--"),
        ("Other special type, \\%", lambda c: pct(coh.loc[c, "other"]), pct(sa["other"])),
        ("ER positive, \\%", lambda c: pct(coh.loc[c, "er"]), pct(sa["er"])),
        ("PR positive, \\%", lambda c: pct(coh.loc[c, "pr"]), pct(sa["pr"])),
        ("HER2 positive, \\%", lambda c: pct(coh.loc[c, "her2"]), pct(sa["her2"])),
        ("T1 ($\\le$20 mm), \\%", lambda c: pct(coh.loc[c, "t1"]), "--"),
        ("T2 (21--50 mm), \\%", lambda c: pct(coh.loc[c, "t2"]), "--"),
        ("$\\ge$T3, \\%", lambda c: pct(coh.loc[c, "t3"]), "--"),
        ("Node positive, \\%", lambda c: pct(coh.loc[c, "n_pos"]), "--"),
        ("Post-menopausal, \\%", lambda c: pct(coh.loc[c, "postmeno"]), "--")]
short = {"METABRIC": "METABRIC", "MSK-2018": "MSK", "Duke MRI": "Duke", "MBCproject": "MBCP", "Sanger": "Sanger",
         "Broad (MX/VN)": "Broad", "BCCRC (TNBC)": "BCCRC", "TCGA-BRCA": "TCGA", "Saudi (KFUH)": "Dammam$^\\dagger$",
         "Saudi (KFMC)": "Riyadh$^\\ddagger$"}
body = ["\\begin{tabular}{l" + "r" * len(cols) + "}", "\\toprule",
        " & " + " & ".join(short[c] for c in cols) + " \\\\",
        "Role & dev & ext & ext & ext & ext & ext & desc & desc & anchor & anchor \\\\", "\\midrule"]
sbcol = {"Patients analysed, $n$": f"{sb['n']}", "Age $\\le$ 50 y, \\%": pct(sb["le50"]), "Grade 1, \\%": pct(sb["g1"]),
         "Grade 2, \\%": pct(sb["g2"]), "Grade 3, \\%": pct(sb["g3"]), "ER positive, \\%": pct(sb["er"]),
         "PR positive, \\%": pct(sb["pr"]), "HER2 positive, \\%": pct(sb["her2"])}
for lab, f, s in rows:
    body.append(lab + " & " + " & ".join(f(c) for c in order) + f" & {s} & {sbcol.get(lab, '--')} \\\\")
body += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_cohorts", "\n".join(body))
for c, k in [("METABRIC", "Metabric"), ("MSK-2018", "Msk"), ("MBCproject", "Mbc"), ("Sanger", "Sanger"),
             ("Broad (MX/VN)", "Broad"), ("BCCRC (TNBC)", "Bccrc"), ("TCGA-BRCA", "Tcga"), ("Duke MRI", "Duke")]:
    mac(f"N{k}", int(coh.loc[c, "n"]), "{:d}")
    mac(f"GThree{k}", 100 * coh.loc[c, "g3"] if not pd.isna(coh.loc[c, "g3"]) else 0, "{:.1f}")
    mac(f"Age{k}", coh.loc[c, "age_median"], "{:.0f}")
graded = [c for c in order if not pd.isna(coh.loc[c, "g3"])]
mac("NGradedTotal", int(coh.loc[graded, "n"].sum()), "{:d}")
mac("NGradedCohorts", len(graded), "{:d}")
mac("NCohorts", len(order), "{:d}")
mac("NAllTotal", int(coh.loc[order, "n"].sum()), "{:d}")
mac("NMetabricRecords", int(flow.query("cohort=='METABRIC' and step=='records'").n.iloc[0]), "{:d}")
mac("NMskSamples", int(flow.query("cohort=='MSK-2018' and step=='samples'").n.iloc[0]), "{:d}")
mac("NMskPatients", int(flow.query("cohort=='MSK-2018' and step=='patients'").n.iloc[0]), "{:d}")

# flow table
fl = ["\\begin{tabular}{llr}", "\\toprule", "Cohort & Step & $n$ \\\\", "\\midrule"]
flow["_o"] = flow.cohort.map({c: i for i, c in enumerate(dict.fromkeys(flow.cohort))})
flow = flow.sort_values("_o", kind="stable")
for _, r in flow.iterrows():
    fl.append(f"{r.cohort} & {r.step} & {r.n} \\\\")
fl += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_flow", "\n".join(fl))

# ------------------------------------------------------------------ Figure 1: grade distributions
fig, ax = plt.subplots(figsize=(6.2, 2.6))
labs = graded + ["Saudi (Dammam)$^\\dagger$", "Saudi (Riyadh)$^\\ddagger$"]
vals = [coh.loc[c, ["g1", "g2", "g3"]].to_numpy(float) for c in graded] + [np.array([sa["g1"], sa["g2"], sa["g3"]]),
                                                                          np.array([sb["g1"], sb["g2"], sb["g3"]])]
pgf("grade_distribution", pd.DataFrame({"label": [l.replace("$^\\dagger$", "$^\\dagger$") for l in labs],
                                        "y": np.arange(len(labs))[::-1],
                                        "g1": [100 * v[0] for v in vals], "g2": [100 * v[1] for v in vals],
                                        "g3": [100 * v[2] for v in vals]}))
ypos = np.arange(len(labs))[::-1]
for yy, v in zip(ypos, vals):
    left = 0
    for k in range(3):
        ax.barh(yy, v[k], left=left, color=SEQ[k], height=0.62, edgecolor="white", linewidth=1.5)
        if v[k] > 0.07:
            ax.text(left + v[k] / 2, yy, f"{100*v[k]:.0f}", ha="center", va="center",
                    color=INK if k == 0 else "white", fontsize=7)
        left += v[k]
ax.set_yticks(ypos, labs)
ax.set_xlim(0, 1)
ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100%"])
ax.grid(axis="y", visible=False)
for k, l in enumerate(["Grade 1", "Grade 2", "Grade 3"]):
    ax.bar(0, 0, color=SEQ[k], label=l)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)
ax.axhline(1.5, color=INK2, lw=0.6, ls=(0, (2, 2)))
savefig(fig, "fig_grade_distribution")

# ------------------------------------------------------------------ Table 2 + Figure 2: associations
at = pd.read_csv(RES / "e1_associations.csv")
nice = {"grade": "Grade", "er": "ER+", "pr": "PR+", "her2": "HER2+", "t_cat": "T category", "n_pos": "Node+",
        "postmeno": "Post-menopausal", "age": "Age", "histo": "Histology"}
mname = {"tau_b": "$\\tau_b$", "V": "$V$", "rho": "$\\rho$"}
tb = ["\\begin{tabular}{llrrrr}", "\\toprule",
      "Pair & Measure & \\multicolumn{2}{c}{METABRIC} & \\multicolumn{2}{c}{MSK-2018} \\\\",
      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", " & & Effect (95\\% CI) & $p_\\mathrm{BH}$ & Effect (95\\% CI) & $p_\\mathrm{BH}$ \\\\",
      "\\midrule"]
for (a, b, k), g in at.groupby(["var_a", "var_b", "measure"], sort=False):
    cells = []
    for c in ["METABRIC", "MSK-2018"]:
        r = g[g.cohort == c]
        if len(r):
            r = r.iloc[0]
            p = "$<$0.001" if r.p_bh < 0.001 else f"{r.p_bh:.3f}"
            extra = f"; $\\varepsilon^2$={r.kw_eps2:.3f}" if k == "rho" else ""
            cells += [f"{r.estimate:+.3f} ({r.ci_lo:+.3f}, {r.ci_hi:+.3f}){extra}", p]
        else:
            cells += ["--", "--"]
    tb.append(f"{nice[a]} $\\times$ {nice[b]} & {mname[k]} & " + " & ".join(cells) + " \\\\")
tb += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_associations", "\n".join(tb))
g = at[at.cohort == "METABRIC"].set_index(["var_a", "var_b"])
mac("TauER", g.loc[("grade", "er"), "estimate"], "{:+.2f}")
mac("TauPR", g.loc[("grade", "pr"), "estimate"], "{:+.2f}")
mac("TauHER", g.loc[("grade", "her2"), "estimate"], "{:+.2f}")
mac("TauT", g.loc[("grade", "t_cat"), "estimate"], "{:+.2f}")
mac("TauN", g.loc[("grade", "n_pos"), "estimate"], "{:+.2f}")
mac("VHist", g.loc[("grade", "histo"), "estimate"], "{:.2f}")
mac("RhoAge", g.loc[("age", "grade"), "estimate"], "{:+.2f}")
mac("NTests", len(at), "{:d}")
mac("NSigTests", int((at.p_bh < 0.05).sum()), "{:d}")

fig, ax = plt.subplots(figsize=(6.2, 3.0))
grade_pairs = at[at.var_a.eq("grade") | at.var_b.eq("grade")].copy()
grade_pairs["lab"] = grade_pairs.apply(lambda r: f"{nice[r.var_a]} × {nice[r.var_b]} ({mname[r.measure].strip('$').replace(chr(92),'')})", axis=1)
labels_ = list(dict.fromkeys(grade_pairs.lab))
for j, (c, col, off) in enumerate([("METABRIC", C1, 0.15), ("MSK-2018", C2, -0.15)]):
    s = grade_pairs[grade_pairs.cohort == c].set_index("lab").loc[labels_]
    yy = np.arange(len(labels_))[::-1] + off
    ax.errorbar(s.estimate, yy, xerr=[s.estimate - s.ci_lo, s.ci_hi - s.estimate], fmt="o", ms=4, color=col,
                elinewidth=1.4, capsize=0, label=c)
ax.axvline(0, color=INK2, lw=0.8)
_pa = {"label": [l.replace("×", "$\\times$").replace("tau_b", "$\\tau_b$").replace("(rho)", "($\\rho$)").replace("(V)", "($V$)") for l in labels_],
       "y": np.arange(len(labels_))[::-1]}
for c, k in [("METABRIC", "met"), ("MSK-2018", "msk")]:
    s_ = grade_pairs[grade_pairs.cohort == c].set_index("lab").reindex(labels_)
    _pa.update({k: s_.estimate.to_numpy(), f"{k}_em": (s_.estimate - s_.ci_lo).to_numpy(), f"{k}_ep": (s_.ci_hi - s_.estimate).to_numpy()})
pgf("associations", pd.DataFrame(_pa))
ax.set_yticks(np.arange(len(labels_))[::-1], labels_)
ax.set_xlabel("Effect size (bootstrap 95% CI)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
savefig(fig, "fig_associations")

# ------------------------------------------------------------------ Table 3: model ladder internal
e2 = pd.read_csv(RES / "e2_summary.csv").set_index("model")
ladder = [m for m in ["majority", "mlr", "ordinal", "knn", "rf", "xgb", "lgbm", "tabpfn"] if m in e2.index]


def dcell(r, k="macro_auc"):
    if k == "macro_auc" and pd.isna(r.get(f"d_{k}", np.nan)):
        return "ref."
    return f"{r[f'd_{k}']:+.3f} ({r[f'd_{k}_lo']:+.3f}, {r[f'd_{k}_hi']:+.3f})"


t3 = ["\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
      "Model & Macro-AUC (95\\% CI) & $\\Delta$ vs LR (95\\% CI) & ORC (95\\% CI) & AUC G1 & AUC G2 & AUC G3 & Macro-F1 (95\\% CI) & QWK & Brier \\\\", "\\midrule"]
for m in ladder:
    r = e2.loc[m]
    if m != "mlr":  # S3 acceptance: the difference shown has the sign of the difference of the two AUCs shown
        assert np.sign(round(r.d_macro_auc, 9)) == np.sign(round(r.macro_auc - e2.loc["mlr", "macro_auc"], 9)), m
        assert abs(r.d_macro_auc - (r.macro_auc - e2.loc["mlr", "macro_auc"])) < 1e-9, m
    t3.append(f"{LABELS[m]} & {ci(r.macro_auc, r.macro_auc_lo, r.macro_auc_hi)} & {dcell(r) if m != 'mlr' else 'ref.'} & "
              f"{ci(r.orc, r.orc_lo, r.orc_hi)} & {r.auc_g1:.3f} & {r.auc_g2:.3f} & "
              f"{r.auc_g3:.3f} & {ci(r.macro_f1, r.macro_f1_lo, r.macro_f1_hi)} & {r.qwk:.3f} & {r.brier:.3f} \\\\")
t3 += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_internal", "\n".join(t3))
# sensitivity: the v1 estimator (AUC of repeat-averaged out-of-fold predictions, a bagged predictor)
t3b = ["\\begin{tabular}{lrrr}", "\\toprule",
       "Model & Macro-AUC, mean of repeats (primary) & Macro-AUC, repeat-averaged predictions & $\\Delta$ vs LR, repeat-averaged (95\\% CI) \\\\", "\\midrule"]
for m in ladder:
    r = e2.loc[m]
    t3b.append(f"{LABELS[m]} & {r.macro_auc:.3f} & {r.macro_auc_avgoof:.3f} & "
               + ("ref." if m == "mlr" else f"{r.davg_macro_auc:+.3f} ({r.davg_macro_auc_lo:+.3f}, {r.davg_macro_auc_hi:+.3f})") + " \\\\")
t3b += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_internal_avgoof", "\n".join(t3b))
best_int = e2.drop("majority").macro_auc.idxmax()
mac("BestIntModel", LABELS[best_int], "{}")
mac("BestIntAuc", e2.loc[best_int, "macro_auc"], "{:.3f}")
mac("BestIntAucLo", e2.loc[best_int, "macro_auc_lo"], "{:.3f}")
mac("BestIntAucHi", e2.loc[best_int, "macro_auc_hi"], "{:.3f}")
mac("MlrIntAuc", e2.loc["mlr", "macro_auc"], "{:.3f}")
mac("OrdIntAuc", e2.loc["ordinal", "macro_auc"], "{:.3f}")
mac("XgbIntAuc", e2.loc["xgb", "macro_auc"], "{:.3f}")
mac("KnnIntAuc", e2.loc["knn", "macro_auc"], "{:.3f}")
mac("IntAucSpread", e2.drop("majority").macro_auc.max() - e2.drop("majority").macro_auc.min(), "{:.3f}")
best_g3 = e2.drop("majority").auc_g3.idxmax()
mac("BestGThreeModel", LABELS[best_g3], "{}")
mac("BestGThreeAuc", e2.loc[best_g3, "auc_g3"], "{:.3f}")
mac("MlrGThreeAuc", e2.loc["mlr", "auc_g3"], "{:.3f}")
mac("MlrGTwoAuc", e2.loc["mlr", "auc_g2"], "{:.3f}")
mac("MlrIntAucLo", e2.loc["mlr", "macro_auc_lo"], "{:.3f}")
mac("MlrIntAucHi", e2.loc["mlr", "macro_auc_hi"], "{:.3f}")
mac("MlrIntOrc", e2.loc["mlr", "orc"], "{:.3f}")
mac("MlrIntOrcLo", e2.loc["mlr", "orc_lo"], "{:.3f}")
mac("MlrIntOrcHi", e2.loc["mlr", "orc_hi"], "{:.3f}")
mac("XgbIntOrc", e2.loc["xgb", "orc"], "{:.3f}")
mac("OrdIntOrc", e2.loc["ordinal", "orc"], "{:.3f}")
mac("IntOrcMinR", e2.drop("majority").orc.min(), "{:.2f}")
mac("IntOrcMaxR", e2.drop("majority").orc.max(), "{:.2f}")
mac("MaxDeltaOrcHi", e2.drop(["majority", "mlr"]).d_orc_hi.max(), "{:.3f}")
mac("XgbDeltaAvg", e2.loc["xgb", "davg_macro_auc"], "{:+.3f}")
mac("MaxDeltaAvgHi", e2.drop(["majority", "mlr"]).davg_macro_auc_hi.max(), "{:.3f}")
mac("NSigBetterAvg", int((e2.drop(["majority", "mlr"]).davg_macro_auc_lo > 0).sum()), "{:d}")
mac("NSigWorseThanLr", int((e2.drop(["majority", "mlr"]).d_macro_auc_hi < 0).sum()), "{:d}")
mac("IntAucMinR", e2.drop("majority").macro_auc.min(), "{:.2f}")
mac("IntAucMaxR", e2.drop("majority").macro_auc.max(), "{:.2f}")
mac("MlrIntFOne", e2.loc["mlr", "macro_f1"], "{:.3f}")
mac("MajIntFOne", e2.loc["majority", "macro_f1"], "{:.3f}")
mac("MaxRepSd", e2.drop("majority").auc_rep_sd.max(), "{:.3f}")
nb = e2.drop(["majority", "mlr"])
mac("MaxDeltaInt", nb.d_macro_auc.abs().max(), "{:.3f}")
mac("MaxDeltaIntHi", nb.d_macro_auc_hi.max(), "{:.3f}")
mac("XgbDeltaInt", e2.loc["xgb", "d_macro_auc"], "{:+.3f}")
mac("XgbDeltaIntLo", e2.loc["xgb", "d_macro_auc_lo"], "{:+.3f}")
mac("XgbDeltaIntHi", e2.loc["xgb", "d_macro_auc_hi"], "{:+.3f}")
mac("NSigBetterThanLr", int((nb.d_macro_auc_lo > 0).sum()), "{:d}")
mac("KnnDeltaInt", e2.loc["knn", "d_macro_auc"], "{:+.3f}")
import json as _json  # noqa: E402
_st = _json.load(open(RES / "optional_models_status.json")) if (RES / "optional_models_status.json").exists() else {}
mac("TabpfnStatus", "run" if "tabpfn" in e2.index else "not run", "{}")
mac("TabpfnLimitation", "" if "tabpfn" in e2.index else
    "The planned tabular foundation model (TabPFN) was not run, because its weights need a registered "
    "account (\\texttt{make tabpfn}). ", "{}")

# ------------------------------------------------------------------ Table 4 + Figure 3: external & LODO
e3 = pd.read_csv(RES / "e3_external.csv")
ext = e3[e3.design == "METABRIC->ext"]
def ext_table(models, name):
    t4 = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
          "Target (features) & Model & $n$ & Macro-AUC (95\\% CI) & ORC (95\\% CI) & G3-AUC (95\\% CI) & Cal. intercept (G3) & Cal. slope (G3) \\\\",
          "\\midrule"]
    for (fs, tgt), g in ext.groupby(["features", "target"], sort=False):
        for m in [x for x in models if x in set(g.model)]:
            r = g[g.model == m].iloc[0]
            cal = ("-- & --" if m == "majority" or pd.isna(r.g3_cal_slope) else f"{r.g3_cal_int:+.2f} & {r.g3_cal_slope:.2f}")
            t4.append(f"{tgt} ({fs}) & {LABELS[m]} & {r.n} & {ci(r.macro_auc, r.macro_auc_lo, r.macro_auc_hi)} & "
                      f"{ci(r.orc, r.orc_lo, r.orc_hi)} & {ci(r.g3_auc, r.g3_auc_lo, r.g3_auc_hi)} & {cal} \\\\")
        t4.append("\\addlinespace")
    save_tab(name, "\n".join(t4[:-1] + ["\\bottomrule", "\\end{tabular}"]))


ext_table(["majority", "mlr", "xgb"], "tab_external")
ext_table(["majority", "mlr", "ordinal", "knn", "rf", "xgb", "lgbm", "tabpfn"], "tab_external_full")
lodo = e3[e3.design == "LODO"]
t5 = ["\\begin{tabular}{llrrrr}", "\\toprule", "Held-out cohort & Model & $n$ & Macro-AUC (95\\% CI) & G3-AUC (95\\% CI) & Macro-F1 \\\\",
      "\\midrule"]
for tgt, g in lodo.groupby("target", sort=False):
    for _, r in g.iterrows():
        t5.append(f"{tgt} & {LABELS[r.model]} & {r.n} & {ci(r.macro_auc, r.macro_auc_lo, r.macro_auc_hi)} & "
                  f"{ci(r.g3_auc, r.g3_auc_lo, r.g3_auc_hi)} & {r.macro_f1:.3f} \\\\")
    t5.append("\\addlinespace")
t5 = t5[:-1] + ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_lodo", "\n".join(t5))

mskf = ext[(ext.target == "MSK-2018") & (ext.features == "full")].set_index("model")
best_ext = mskf.drop("majority").macro_auc.idxmax()
mac("BestExtModel", LABELS[best_ext], "{}")
mac("BestExtAuc", mskf.loc[best_ext, "macro_auc"], "{:.3f}")
mac("BestExtAucLo", mskf.loc[best_ext, "macro_auc_lo"], "{:.3f}")
mac("BestExtAucHi", mskf.loc[best_ext, "macro_auc_hi"], "{:.3f}")
mac("MlrExtAuc", mskf.loc["mlr", "macro_auc"], "{:.3f}")
mac("XgbExtAuc", mskf.loc["xgb", "macro_auc"], "{:.3f}")
mac("MlrExtGThree", mskf.loc["mlr", "g3_auc"], "{:.3f}")
mac("NMskExt", int(mskf.loc["mlr", "n"]), "{:d}")
core = ext[ext.features == "core"]
mac("CoreExtAucMin", core[core.model != "majority"].macro_auc.min(), "{:.3f}")
mac("CoreExtAucMax", core[core.model != "majority"].macro_auc.max(), "{:.3f}")
mac("LodoAucMin", lodo.macro_auc.min(), "{:.3f}")
allext = pd.concat([ext[ext.model != "majority"], lodo])
mac("ExtAucMin", allext.macro_auc.min(), "{:.2f}")
mac("ExtAucMax", allext.macro_auc.max(), "{:.2f}")
coremsk = core[(core.target == "MSK-2018") & (core.model != "majority")]
mac("CoreMskMin", coremsk.macro_auc.min(), "{:.2f}")
mac("CoreMskMax", coremsk.macro_auc.max(), "{:.2f}")
fullmsk = ext[(ext.features == "full") & (ext.target == "MSK-2018") & (ext.model != "majority")]
mac("FullMskMin", fullmsk.macro_auc.min(), "{:.2f}")
mac("FullMskMax", fullmsk.macro_auc.max(), "{:.2f}")
mac("LodoAucMax", lodo.macro_auc.max(), "{:.3f}")
dkf = ext[(ext.target == "Duke MRI") & (ext.features == "full")].set_index("model")
mac("NDukeExt", int(dkf.loc["mlr", "n"]), "{:d}")
mac("MlrDukeAuc", dkf.loc["mlr", "macro_auc"], "{:.3f}")
mac("MlrDukeAucLo", dkf.loc["mlr", "macro_auc_lo"], "{:.3f}")
mac("MlrDukeAucHi", dkf.loc["mlr", "macro_auc_hi"], "{:.3f}")
mac("MlrDukeGThree", dkf.loc["mlr", "g3_auc"], "{:.3f}")
mac("FullDukeMin", dkf.drop("majority").macro_auc.min(), "{:.2f}")
mac("FullDukeMax", dkf.drop("majority").macro_auc.max(), "{:.2f}")
mac("MlrMskAucLo", mskf.loc["mlr", "macro_auc_lo"], "{:.3f}")
mac("MlrMskAucHi", mskf.loc["mlr", "macro_auc_hi"], "{:.3f}")
mac("MlrExtOrc", mskf.loc["mlr", "orc"], "{:.3f}")
mac("MlrDukeOrc", dkf.loc["mlr", "orc"], "{:.3f}")
exd = ext[ext.model.isin(["ordinal", "knn", "rf", "xgb", "lgbm", "tabpfn"])]
mac("NExtComparisons", len(exd), "{:d}")
mac("NExtSigBetter", int((exd.d_macro_auc_lo > 0).sum()), "{:d}")
mac("NExtSigWorse", int((exd.d_macro_auc_hi < 0).sum()), "{:d}")

meta = pd.read_csv(RES / "e3_meta.csv")
qn = {"macro_auc": "Macro-AUC", "orc": "ORC", "g3_auc": "G3-AUC", "g3_cal_int": "Calibration intercept (G3)"}
tmeta = ["\\begin{tabular}{lllrrrr}", "\\toprule",
         "Feature set & Model & Measure & Cohorts & Pooled (95\\% CI) & 95\\% prediction interval & $\\tau^2$ \\\\", "\\midrule"]
for (fs, mdl), g in meta[meta.model.isin(["mlr", "xgb"])].groupby(["features", "model"], sort=False):
    for _, r in g.iterrows():
        f_ = "{:+.2f}" if r.quantity == "g3_cal_int" else "{:.3f}"
        pi = "not estimable ($k<3$)" if pd.isna(r.pi_lo) else f"{f_.format(r.pi_lo)} to {f_.format(r.pi_hi)}"
        tmeta.append(f"{fs} & {LABELS[mdl]} & {qn[r.quantity]} & {int(r.k)} & {f_.format(r.est)} ({f_.format(r.lo)} to {f_.format(r.hi)}) & {pi} & {r.tau2:.3f} \\\\")
    tmeta.append("\\addlinespace")
save_tab("tab_meta", "\n".join(tmeta[:-1] + ["\\bottomrule", "\\end{tabular}"]))
mx = meta.set_index(["features", "model", "quantity"])
for fs, F in [("core", "Core"), ("full", "Full")]:
    for q, Q, f_ in [("macro_auc", "Auc", "{:.2f}"), ("orc", "Orc", "{:.2f}"), ("g3_cal_int", "CalInt", "{:+.2f}")]:
        r = mx.loc[(fs, "mlr", q)]
        mac(f"Meta{F}{Q}", r.est, f_)
        mac(f"Meta{F}{Q}Lo", r.lo, f_)
        mac(f"Meta{F}{Q}Hi", r.hi, f_)
        if fs == "core":
            mac(f"Meta{F}{Q}PiLo", r.pi_lo, f_)
            mac(f"Meta{F}{Q}PiHi", r.pi_hi, f_)
    mac(f"Meta{F}K", int(mx.loc[(fs, "mlr", "macro_auc"), "k"]), "{:d}")
mac("MetaCoreAucPiExcludesChance", "above" if mx.loc[("core", "mlr", "macro_auc"), "pi_lo"] > 0.5 else "not above", "{}")

# forest plot: LR, core feature set, the five external cohorts
fc = ext[(ext.features == "core") & (ext.model == "mlr")].reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
yy = np.arange(len(fc) + 1)[::-1]
for ax, q, lab, null in [(axes[0], "macro_auc", "Macro-AUC (95% CI)", 0.5), (axes[1], "g3_cal_int", "Calibration intercept, grade 3 (95% CI)", 0.0)]:
    if q == "macro_auc":
        est, lo, hi = fc.macro_auc, fc.macro_auc_lo, fc.macro_auc_hi
    else:
        est, lo, hi = fc.g3_cal_int, fc.g3_cal_int - 1.96 * fc.g3_cal_int_se, fc.g3_cal_int + 1.96 * fc.g3_cal_int_se
    ax.errorbar(est, yy[:-1], xerr=[est - lo, hi - est], fmt="o", ms=4, color=C1, elinewidth=1.4)
    r = mx.loc[("core", "mlr", q)]
    ax.plot([r.pi_lo, r.pi_hi], [yy[-1], yy[-1]], color=INK2, lw=1.0)
    ax.plot([r.lo, r.est, r.hi, r.est, r.lo], [yy[-1], yy[-1] + 0.22, yy[-1], yy[-1] - 0.22, yy[-1]], color=C1, lw=1.4)
    ax.axvline(null, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel(lab)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yy, [f"{t} (n={n})" for t, n in zip(fc.target, fc.n)] + ["Pooled (diamond: 95% CI; line: 95% PI)"])
fig.tight_layout()
savefig(fig, "fig_external_forest")

fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.6), sharey=True)
models_ = ["mlr", "ordinal", "knn", "rf", "xgb", "lgbm"] + (["tabpfn"] if "tabpfn" in e2.index else [])
yy = np.arange(len(models_))[::-1]
panels = [("Internal (METABRIC CV)", e2.loc[models_, ["macro_auc", "macro_auc_lo", "macro_auc_hi"]]),
          ("External: MSK-2018 (full)", ext[(ext.target == "MSK-2018") & (ext.features == "full")].set_index("model").reindex(models_)[["macro_auc", "macro_auc_lo", "macro_auc_hi"]]),
          ("External: Duke MRI (full)", ext[(ext.target == "Duke MRI") & (ext.features == "full")].set_index("model").reindex(models_)[["macro_auc", "macro_auc_lo", "macro_auc_hi"]]),
          ("External: MBCproject (core)", ext[(ext.target == "MBCproject") & (ext.features == "core")].set_index("model").reindex(models_)[["macro_auc", "macro_auc_lo", "macro_auc_hi"]])]
_pl = {"label": [LABELS[m] for m in models_], "y": yy}
for (t, s_), k in zip(panels, ["int", "msk", "duke", "mbcp"]):
    _pl.update({k: s_.macro_auc.to_numpy(), f"{k}_em": (s_.macro_auc - s_.macro_auc_lo).to_numpy(),
                f"{k}_ep": (s_.macro_auc_hi - s_.macro_auc).to_numpy()})
pgf("model_ladder", pd.DataFrame(_pl))
for ax, (t, s), col in zip(axes, panels, [C1, C2, C4, C3]):
    ok = s.macro_auc.notna().to_numpy()
    ax.errorbar(s.macro_auc[ok], yy[ok], xerr=[(s.macro_auc - s.macro_auc_lo)[ok], (s.macro_auc_hi - s.macro_auc)[ok]],
                fmt="o", ms=4, color=col, elinewidth=1.4)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.set_title(t, fontsize=7.5, color=INK)
    ax.set_xlim(0.45, 0.85)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yy, [LABELS[m] for m in models_])
fig.supxlabel("Macro-averaged one-vs-rest AUC (95% CI); dashed = chance", fontsize=8)
savefig(fig, "fig_model_ladder")

# ------------------------------------------------------------------ Table 6 + Figure 4: leakage
lk = pd.read_csv(RES / "e4_leakage.csv")
t6 = ["\\begin{tabular}{p{6.2cm}lrrr}", "\\toprule", "Scenario & Model & Honest AUC & Leaky AUC & Inflation (95\\% CI) \\\\", "\\midrule"]
for _, r in lk.iterrows():
    t6.append(f"{r.scenario} & {r.label}{'' if r.paired else '$^a$'} & {r.honest_auc:.3f} & {r.leaky_auc:.3f} & "
              f"{r.inflation:+.3f} ({r.infl_lo:+.3f}, {r.infl_hi:+.3f}) \\\\")
t6 += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_leakage", "\n".join(t6))
_mx = lk.loc[lk.inflation.idxmax()]
mac("LeakMaxInfl", _mx.inflation, "{:+.3f}")
mac("LeakMaxInflLo", _mx.infl_lo, "{:+.3f}")
mac("LeakMaxInflHi", _mx.infl_hi, "{:+.3f}")
mac("LeakMinInfl", lk.inflation.min(), "{:+.3f}")
mac("NLeakRows", len(lk), "{:d}")
mac("NLeakSig", int((lk.infl_lo > 0).sum()), "{:d}")
mac("LeakRepeats", int(lk.repeats.iloc[0]), "{:d}")
npi = lk[lk.scenario.str.contains("NPI")].set_index("model")
mac("NpiHonest", npi.loc["xgb", "honest_auc"], "{:.3f}")
mac("NpiLeaky", npi.loc["xgb", "leaky_auc"], "{:.3f}")
smo = lk[lk.scenario.str.contains("SMOTE")].set_index("model")
mac("SmoteHonestKnn", smo.loc["knn", "honest_auc"], "{:.3f}")
mac("SmoteLeakyKnn", smo.loc["knn", "leaky_auc"], "{:.3f}")
sg = lk[lk.scenario.str.contains("components") & lk.scenario.str.contains("Sanger")].iloc[0]
sd = lk[lk.scenario.str.contains("components") & lk.scenario.str.contains("Duke")].iloc[0]
mac("CompHonestDuke", sd.honest_auc, "{:.3f}")
mac("CompLeakyDuke", sd.leaky_auc, "{:.3f}")
mac("CompHonest", sg.honest_auc, "{:.3f}")
mac("CompLeaky", sg.leaky_auc, "{:.3f}")
rec = lk[lk.scenario.str.contains("Record")].set_index("model")
mac("RecHonestKnn", rec.loc["knn", "honest_auc"], "{:.3f}")
mac("RecLeakyKnn", rec.loc["knn", "leaky_auc"], "{:.3f}")
mac("RecInflKnn", rec.loc["knn", "inflation"], "{:+.3f}")
mac("RecInflKnnLo", rec.loc["knn", "infl_lo"], "{:+.3f}")
mac("RecInflKnnHi", rec.loc["knn", "infl_hi"], "{:+.3f}")
mac("NpiInfl", npi.loc["xgb", "inflation"], "{:+.3f}")
mac("NpiInflLo", npi.loc["xgb", "infl_lo"], "{:+.3f}")
mac("NpiInflHi", npi.loc["xgb", "infl_hi"], "{:+.3f}")

fig, ax = plt.subplots(figsize=(6.2, 2.4))
short_s = {"Target": "NPI as predictor", "SMOTE": "SMOTE/impute before split", "Grade components": "Grade components",
           "Record": "Record-level split"}
lk["lab"] = lk.scenario.map(lambda x: next(v for k, v in short_s.items() if x.startswith(k))) + " · " + lk.label.str.replace(" (leaf size 1)", "")
yy = np.arange(len(lk))[::-1]
pgf("leakage", pd.DataFrame({"label": lk.lab.str.replace("·", "--").to_numpy(), "y": yy, "honest": lk.honest_auc,
                             "leaky": lk.leaky_auc}))
for y_, (_, r) in zip(yy, lk.iterrows()):
    ax.plot([r.honest_auc, r.leaky_auc], [y_, y_], color=GRID, lw=2.2, zorder=1)
ax.scatter(lk.honest_auc, yy, color=C1, s=22, zorder=2, label="Correct protocol")
ax.scatter(lk.leaky_auc, yy, color=C2, s=22, zorder=2, label="Leaky protocol")
ax.set_yticks(yy, lk.lab)
ax.set_xlabel("Macro-AUC (cross-validated)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
savefig(fig, "fig_leakage")

# ------------------------------------------------------------------ Figure 5: calibration + DCA
cal = pd.read_csv(RES / "e5_calibration.csv")
cur = pd.read_csv(RES / "e5_curves.csv")
dca = pd.read_csv(RES / "e5_dca.csv")
t7 = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
      "Model & Setting & $n$ & Obs. G3 & Mean pred. & Intercept & Slope & G3-AUC \\\\", "\\midrule"]
for _, r in cal.iterrows():
    t7.append(f"{LABELS[r.model]} & {r.set} & {r.n} & {r.prev:.3f} & {r.mean_pred:.3f} & {r.cal_int:+.2f} & {r.cal_slope:.2f} & {r.auc:.3f} \\\\")
t7 += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_calibration", "\n".join(t7))
cx = cal.set_index(["model", "set"])
mac("CalIntMskRaw", cx.loc[("mlr", "MSK-2018 (external)"), "cal_int"], "{:+.2f}")
mac("CalSlopeMskRaw", cx.loc[("mlr", "MSK-2018 (external)"), "cal_slope"], "{:.2f}")
mac("CalIntMskRec", cx.loc[("mlr", "MSK-2018 (intercept-updated)"), "cal_int"], "{:+.2f}")
mac("CalSlopeInt", cx.loc[("mlr", "METABRIC (internal CV)"), "cal_slope"], "{:.2f}")
mac("CalSlopeIntXgb", cx.loc[("xgb", "METABRIC (internal CV)"), "cal_slope"], "{:.2f}")
mac("PrevMsk", cx.loc[("mlr", "MSK-2018 (external)"), "prev"], "{:.2f}")
mac("PredMsk", cx.loc[("mlr", "MSK-2018 (external)"), "mean_pred"], "{:.2f}")
mac("CalIntDukeRaw", cx.loc[("mlr", "Duke MRI (external)"), "cal_int"], "{:+.2f}")
mac("CalSlopeDukeRaw", cx.loc[("mlr", "Duke MRI (external)"), "cal_slope"], "{:.2f}")
mac("CalIntDukeRec", cx.loc[("mlr", "Duke MRI (intercept-updated)"), "cal_int"], "{:+.2f}")
mac("PrevDuke", cx.loc[("mlr", "Duke MRI (external)"), "prev"], "{:.2f}")
mac("PredDuke", cx.loc[("mlr", "Duke MRI (external)"), "mean_pred"], "{:.2f}")
mac("CalSlopeMskXgb", cx.loc[("xgb", "MSK-2018 (external)"), "cal_slope"], "{:.2f}")
for s_, k in [("METABRIC (internal CV)", "int"), ("MSK-2018 (external)", "msk"), ("MSK-2018 (intercept-updated)", "mskrec"),
              ("Duke MRI (external)", "duke"), ("Duke MRI (intercept-updated)", "dukerec")]:
    c = cur[(cur.model == "mlr") & (cur.set == s_)]
    c = c.iloc[np.linspace(0, len(c) - 1, min(len(c), 120)).astype(int)]
    pgf(f"cal_{k}", pd.DataFrame({"p": c.p.to_numpy(), "obs": c.obs.to_numpy()}))
_d = {}
for s_, k in [("METABRIC (internal CV)", "int"), ("MSK-2018 (external)", "msk"), ("Duke MRI (external)", "duke")]:
    d = dca[(dca.model_name == "mlr") & (dca.set == s_)].set_index("threshold")
    _d[f"model_{k}"], _d[f"all_{k}"] = d.model, d.treat_all
pgf("dca", pd.DataFrame(_d).rename_axis("threshold").reset_index())
oe = pd.read_csv(RES / "e5_oe.csv")
t7b = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
       "Model & Setting & Obs. G1 & Pred. G1 & Obs. G2 & Pred. G2 & Obs. G3 & Pred. G3 \\\\", "\\midrule"]
for _, r in oe.iterrows():
    t7b.append(f"{LABELS[r.model]} & {r.set} & " + " & ".join(f"{pct(r[f'obs_g{k}'])} & {pct(r[f'pred_g{k}'])}" for k in (1, 2, 3)) + " \\\\")
t7b += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_oe", "\n".join(t7b))

fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
sets = [("METABRIC (internal CV)", C1), ("MSK-2018 (external)", C2), ("MSK-2018 (intercept-updated)", C3),
        ("Duke MRI (external)", C4)]
for s_, col in sets:
    c = cur[(cur.model == "mlr") & (cur.set == s_)]
    axes[0].plot(c.p, c.obs, color=col, lw=2, label=s_)
axes[0].plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (2, 2)))
axes[0].set_xlabel("Predicted P(grade 3)")
axes[0].set_ylabel("Observed proportion (LOWESS)")
axes[0].set_xlim(0, 1)
axes[0].set_ylim(0, 1)
axes[0].legend(fontsize=6.5, loc="upper left")
axes[0].set_title("Calibration, multinomial LR", fontsize=7.5)
for s_, col in sets[:2]:
    d = dca[(dca.model_name == "mlr") & (dca.set == s_)]
    axes[1].plot(d.threshold, d.model, color=col, lw=2, label=f"Model — {s_.split(' (')[0]}")
    axes[1].plot(d.threshold, d.treat_all, color=col, lw=1, ls=(0, (3, 2)), label=f"Treat all — {s_.split(' (')[0]}")
axes[1].axhline(0, color=INK2, lw=0.8)
axes[1].set_xlim(0.05, 0.85)
axes[1].set_ylim(-0.05, 0.7)
axes[1].set_xlabel("Threshold probability for grade 3")
axes[1].set_ylabel("Net benefit")
axes[1].legend(fontsize=6.2)
axes[1].set_title("Decision curves, multinomial LR", fontsize=7.5)
fig.tight_layout()
savefig(fig, "fig_calibration_dca")

# net benefit at clinically plausible thresholds
for s_, k in [("METABRIC (internal CV)", "Int"), ("MSK-2018 (external)", "Ext"), ("Duke MRI (external)", "Duke")]:
    d = dca[(dca.model_name == "mlr") & (dca.set == s_)].set_index("threshold")
    adv = d.model - np.maximum(d.treat_all, 0)
    useful = adv[adv > 0.005].index
    mac(f"DcaLo{k}", useful.min() if len(useful) else np.nan, "{:.2f}")
    mac(f"DcaHi{k}", useful.max() if len(useful) else np.nan, "{:.2f}")

# ------------------------------------------------------------------ Table 8 + Figure 6: SHAP & ORs
sh = pd.read_csv(RES / "e6_shap.csv").sort_values("mean_abs_shap", ascending=False)
fn = {"age": "Age", "postmeno": "Post-menopausal", "er": "ER positive", "pr": "PR positive", "her2": "HER2 positive",
      "hist_ilc": "ILC (vs IDC)", "hist_mixed": "Mixed (vs IDC)", "hist_other": "Other type (vs IDC)",
      "t_cat": "T category", "n_pos": "Node positive"}
orr = pd.read_csv(RES / "e6_ordinal_or.csv").set_index("term")
t8 = ["\\begin{tabular}{lrrlrl}", "\\toprule",
      "Feature & mean$|$SHAP$|$ & Direction $\\rho$ (95\\% CI) & Expected & Agrees & Ordinal OR (95\\% CI) \\\\", "\\midrule"]
for _, r in sh.iterrows():
    e = {1: "$\\uparrow$", -1: "$\\downarrow$"}.get(r.expected if not pd.isna(r.expected) else 0, "--")
    ag = "--" if pd.isna(r.agrees) else ("yes" if str(r.agrees) == "True" else "\\textbf{no}")
    o = orr.loc[r.feature]
    unit = " (per 10 y)" if r.feature == "age" else ""
    t8.append(f"{fn[r.feature]}{unit} & {r.mean_abs_shap:.3f} & {r.direction_rho:+.2f} ({r.rho_lo:+.2f}, {r.rho_hi:+.2f}) & "
              f"{e} & {ag} & {o.OR:.2f} ({o.OR_lo:.2f}--{o.OR_hi:.2f}) \\\\")
t8 += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_shap", "\n".join(t8))
pgf("shap", pd.DataFrame({"label": [fn[f] for f in sh.feature][::-1], "y": np.arange(len(sh)),
                          "meanabs": sh.mean_abs_shap.to_numpy()[::-1], "rho": sh.direction_rho.to_numpy()[::-1],
                          "rho_em": (sh.direction_rho - sh.rho_lo).to_numpy()[::-1],
                          "rho_ep": (sh.rho_hi - sh.direction_rho).to_numpy()[::-1]}))
nexp = sh.expected.notna().sum()
nag = (sh.agrees.astype(str) == "True").sum()
mac("ShapAgree", f"{nag} of {nexp}", "{}")
mac("ShapTop", fn[sh.iloc[0].feature], "{}")
mac("ShapSecond", fn[sh.iloc[1].feature], "{}")
mac("OrER", orr.loc["er", "OR"], "{:.2f}")
mac("OrERlo", orr.loc["er", "OR_lo"], "{:.2f}")
mac("OrERhi", orr.loc["er", "OR_hi"], "{:.2f}")
mac("OrILC", orr.loc["hist_ilc", "OR"], "{:.2f}")
mac("OrILClo", orr.loc["hist_ilc", "OR_lo"], "{:.2f}")
mac("OrILChi", orr.loc["hist_ilc", "OR_hi"], "{:.2f}")
mac("OrHer", orr.loc["her2", "OR"], "{:.2f}")
mac("NOrdinal", int(orr.n.iloc[0]), "{:d}")

# The beeswarm needs per-patient SHAP values, which hold patient-level data and are therefore not
# distributed (results/*.npz). Without the file the committed figure is kept; `run.py e6` recreates it.
if (RES / "e6_shap_values.npz").exists():
    z = np.load(RES / "e6_shap_values.npz", allow_pickle=True)
    sv, Xv, colsv = z["sv3"], z["X"], list(z["cols"])
    ordf = list(sh.feature)[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    rng = np.random.default_rng(0)
    from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
    cmap = LinearSegmentedColormap.from_list("fv", [C1, "#d9d8d4", C2])
    for i, f in enumerate(ordf):
        j = colsv.index(f)
        x = Xv[:, j]
        xn = (x - np.nanmin(x)) / (np.nanmax(x) - np.nanmin(x) + 1e-9)
        ax.scatter(sv[:, j], i + rng.uniform(-0.28, 0.28, len(x)), c=cmap(xn), s=3, alpha=0.6, linewidths=0)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(ordf)), [fn[f] for f in ordf])
    ax.set_xlabel("SHAP value for grade 3 (log-odds contribution), XGBoost")
    ax.grid(axis="y", visible=False)
    sm_ = plt.cm.ScalarMappable(cmap=cmap)
    cb = fig.colorbar(sm_, ax=ax, pad=0.01, fraction=0.03)
    cb.set_ticks([0, 1], labels=["low", "high"])
    cb.set_label("Feature value", fontsize=7)
    savefig(fig, "fig_shap")
else:
    print("note: results/e6_shap_values.npz not found; kept the existing fig_shap (run stage e6 to redraw it)")

# ------------------------------------------------------------------ Table 9 + Figure 7: Saudi transport
tr = pd.read_csv(RES / "e7_transport.csv")
pool = pd.read_csv(RES / "e7_pooled_saudi.csv").set_index("quantity")
agesens = pd.read_csv(RES / "e7_age_sensitivity.csv")
t9 = ["\\begin{tabular}{lllrrrrrr}", "\\toprule",
      "Anchor & Cohort & Quantity & G1 & G2 & G3 (95\\% CI) & ESS & Macro-AUC & G3-AUC \\\\", "\\midrule"]
for (ak, c), g in tr.groupby(["anchor", "cohort"], sort=False):
    r0 = g.iloc[0]
    lab = r0.anchor_label + ("$^\\ddagger$" if ak == "saudi_durrani2025" else "$^\\dagger$")
    t9.append(f"{lab} & {c} & observed & {pct(r0.obs_g1)} & {pct(r0.obs_g2)} & {pct(r0.obs_g3)} & {r0.n_raked} & & \\\\")
    t9.append(f" & & re-weighted & {pct(r0.rw_g1)} & {pct(r0.rw_g2)} & {pct(r0.rw_g3)} ({pct(r0.rw_g3_lo)}--{pct(r0.rw_g3_hi)}) & {r0.ess:.0f} & & \\\\")
    r = g[g.model == "mlr"].iloc[0]
    t9.append(f" & & LR predicted (weighted) & {pct(r.pred_g1)} & {pct(r.pred_g2)} & {pct(r.pred_g3)} & & "
              f"{r.auc_unw:.3f}$\\to${r.auc_w:.3f} & {r.g3auc_unw:.3f}$\\to${r.g3auc_w:.3f} \\\\")
    t9.append(f" & & published & {pct(r0.saudi_g1)} & {pct(r0.saudi_g2)} & {pct(r0.saudi_g3)} & & & \\\\")
    t9.append("\\addlinespace")
t9.append(f"Pooled Saudi anchors (random effects) & & published & {pct(pool.loc['g1','pooled'])} & -- & "
          f"{pct(pool.loc['g3','pooled'])} ({pct(pool.loc['g3','lo'])}--{pct(pool.loc['g3','hi'])}) & & & \\\\")
t9 += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_transport", "\n".join(t9))

def trow(anchor, cohort, model="mlr"):
    return tr[(tr.anchor == anchor) & (tr.cohort == cohort) & (tr.model == model)].iloc[0]

m0 = trow("saudi_kussaibi2021", "METABRIC")
mac("RwGThreeMet", 100 * m0.rw_g3, "{:.1f}")
mac("RwGThreeMetLo", 100 * m0.rw_g3_lo, "{:.1f}")
mac("RwGThreeMetHi", 100 * m0.rw_g3_hi, "{:.1f}")
mac("ObsGThreeMet", 100 * m0.obs_g3, "{:.1f}")
mac("RwGOneMet", 100 * m0.rw_g1, "{:.1f}")
mac("RwGTwoMet", 100 * m0.rw_g2, "{:.1f}")
mac("EssMet", m0.ess, "{:.0f}")
mac("EssRedPct", 100 * (1 - m0.ess / m0.n_raked), "{:.0f}")
mac("PredGThreeMet", 100 * m0.pred_g3, "{:.1f}")
mac("OverPredPP", 100 * (m0.pred_g3 - SA["grade"][3]), "{:.0f}")
mac("NRakedMet", int(m0.n_raked), "{:d}")
mac("AucUnwMet", m0.auc_unw, "{:.3f}")
mac("AucWMet", m0.auc_w, "{:.3f}")
m1 = trow("saudi_kussaibi2021", "MSK-2018")
mac("RwGThreeMsk", 100 * m1.rw_g3, "{:.1f}")
mac("ObsGThreeMsk", 100 * m1.obs_g3, "{:.1f}")
mac("AucWMsk", m1.auc_w, "{:.3f}")
m2 = trow("saudi_kussaibi2021", "Duke MRI")
mac("RwGThreeDuke", 100 * m2.rw_g3, "{:.1f}")
mac("ObsGThreeDuke", 100 * m2.obs_g3, "{:.1f}")
m3 = trow("saudi_durrani2025", "METABRIC")
mac("RwGThreeMetB", 100 * m3.rw_g3, "{:.1f}")
mac("RwGThreeMetBLo", 100 * m3.rw_g3_lo, "{:.1f}")
mac("RwGThreeMetBHi", 100 * m3.rw_g3_hi, "{:.1f}")
mac("SaudiGThreeB", 100 * SB["grade"][3], "{:.1f}")
mac("PoolGThree", 100 * pool.loc["g3", "pooled"], "{:.1f}")
mac("PoolGThreeLo", 100 * pool.loc["g3", "lo"], "{:.1f}")
mac("PoolGThreeHi", 100 * pool.loc["g3", "hi"], "{:.1f}")
mac("PoolK", int(pool.loc["g3", "k_studies"]), "{:d}")
mac("PoolN", int(pool.loc["g3", "n_total"]), "{:d}")
mac("PoolGThreeAll", 100 * pool.loc["g3_all", "pooled"], "{:.1f}")
mac("PoolGThreeAllLo", 100 * pool.loc["g3_all", "lo"], "{:.1f}")
mac("PoolGThreeAllHi", 100 * pool.loc["g3_all", "hi"], "{:.1f}")
a_ = agesens[(agesens.anchor == "saudi_kussaibi2021")]
mac("AgeSensMin", 100 * a_.rw_g3.min(), "{:.1f}")
mac("AgeSensMax", 100 * a_.rw_g3.max(), "{:.1f}")
mac("AgeSensLo", 100 * a_.age_le50.min(), "{:.0f}")
mac("AgeSensHi", 100 * a_.age_le50.max(), "{:.0f}")
mac("RwGThreeAllMin", 100 * tr.rw_g3.min(), "{:.1f}")
_k = tr[(tr.anchor == "saudi_kussaibi2021") & (tr.model == "mlr")].set_index("cohort")
_sh = 100 * (_k.rw_g3 - _k.obs_g3)
mac("ShiftMin", _sh.min(), "{:+.1f}")
mac("ShiftMax", _sh.max(), "{:+.1f}")
mac("ObsGThreeMin", 100 * _k.obs_g3.min(), "{:.1f}")
mac("ObsGThreeMax", 100 * _k.obs_g3.max(), "{:.1f}")
mac("RwGThreeKMin", 100 * _k.rw_g3.min(), "{:.1f}")
mac("RwGThreeKMax", 100 * _k.rw_g3.max(), "{:.1f}")
mac("SaudiGThreeA", 100 * SA["grade"][3], "{:.1f}")
mac("RwGThreeAllMax", 100 * tr.rw_g3.max(), "{:.1f}")

rows_ = []
for ak, sa_ in [("saudi_kussaibi2021", SA), ("saudi_durrani2025", SB)]:
    tag = "$^\\ddagger$" if ak == "saudi_durrani2025" else "$^\\dagger$"
    for c in ["METABRIC", "MSK-2018", "Duke MRI"]:
        r = trow(ak, c)
        rows_.append((f"{c} $\\to$ {sa_['label'].split(' (')[0]}", [r.rw_g1, r.rw_g2, r.rw_g3], r.rw_g3_lo, r.rw_g3_hi))
    rows_.append((f"{sa_['label']} published{tag}", [sa_["grade"][1], sa_["grade"][2], sa_["grade"][3]], np.nan, np.nan))
pgf("transport", pd.DataFrame({"label": [r[0] for r in rows_], "y": np.arange(len(rows_))[::-1],
                               "g1": [100 * r[1][0] for r in rows_], "g2": [100 * r[1][1] for r in rows_],
                               "g3": [100 * r[1][2] for r in rows_]}))
fig, ax = plt.subplots(figsize=(6.2, 3.0))
yy = np.arange(len(rows_))[::-1]
for y_, (l, v, lo, hi) in zip(yy, rows_):
    left = 0
    for k in range(3):
        ax.barh(y_, v[k], left=left, color=SEQ[k], height=0.62, edgecolor="white", linewidth=1.5)
        if v[k] > 0.07:
            ax.text(left + v[k] / 2, y_, f"{100*v[k]:.0f}", ha="center", va="center", color=INK if k == 0 else "white", fontsize=7)
        left += v[k]
ax.set_yticks(yy, [r[0].replace("$\\to$", "→") for r in rows_])
ax.set_xlim(0, 1)
ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100%"])
ax.grid(axis="y", visible=False)
for k, l in enumerate(["Grade 1", "Grade 2", "Grade 3"]):
    ax.bar(0, 0, color=SEQ[k], label=l)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)
ax.axhline(3.5, color=INK2, lw=0.6, ls=(0, (2, 2)))
savefig(fig, "fig_transport")

ta = ["\\begin{tabular}{rrrrr}", "\\toprule", "Assumed share $\\le$50 y & ESS & G1 & G2 & G3 \\\\", "\\midrule"]
for _, r in a_.iterrows():
    ta.append(f"{100*r.age_le50:.0f}\\% & {r.ess:.0f} & {pct(r.rw_g1)} & {pct(r.rw_g2)} & {pct(r.rw_g3)} \\\\")
ta += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_agesens", "\n".join(ta))

# ------------------------------------------------------------------ multiple imputation (R4)
mi = pd.read_csv(RES / "e2mi.csv")
tm = ["\\begin{tabular}{llrrrrr}", "\\toprule", "Model & Missing-data method & $n$ & Macro-AUC (95\\% CI) & G3-AUC & Macro-F1 & Brier \\\\", "\\midrule"]
for _, r in mi.iterrows():
    tm.append(f"{LABELS[r.model]} & {r.method} & {r.n} & {ci(r.macro_auc, r.macro_auc_lo, r.macro_auc_hi)} & {r.g3_auc:.3f} & {r.macro_f1:.3f} & {r.brier:.3f} \\\\")
tm += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_mi", "\n".join(tm))
mim = mi[mi.method.str.startswith("Multiple")].set_index("model")
mac("MIDiffMax", (mim.macro_auc - mim.si_macro_auc).abs().max(), "{:.3f}")
mac("MIMlrAuc", mim.loc["mlr", "macro_auc"], "{:.3f}")
mac("MIXgbAuc", mim.loc["xgb", "macro_auc"], "{:.3f}")
ccm = mi[mi.method.str.startswith("Complete")].set_index("model")
mac("NComplete", int(ccm.loc["mlr", "n"]), "{:d}")
mac("CCMlrAuc", ccm.loc["mlr", "macro_auc"], "{:.3f}")
mac("MIm", cfg_m := yaml.safe_load(open(ROOT / "configs" / "experiment.yaml"))["mi"]["m"], "{:d}")

# ------------------------------------------------------------------ Duke radiomics (R10 / E9)
e9 = pd.read_csv(RES / "e9_duke_radiomics.csv").set_index("design")
nm = {"clinical": "Clinical (full set)", "radiomics": "DCE-MRI radiomics (529 features)", "fusion": "Clinical + radiomics"}
tr9 = ["\\begin{tabular}{lrrrrr}", "\\toprule",
       "Model (L2 logistic) & Features & Macro-AUC (95\\% CI) & G3-AUC (95\\% CI) & $\\Delta$ macro-AUC vs clinical (95\\% CI) & Brier \\\\", "\\midrule"]
for d_, r in e9.iterrows():
    dd = "ref." if d_ == "clinical" else f"{r.d_macro_auc:+.3f} ({r.d_macro_auc_lo:+.3f}, {r.d_macro_auc_hi:+.3f})"
    tr9.append(f"{nm[d_]} & {int(r.n_features)} & {ci(r.macro_auc, r.macro_auc_lo, r.macro_auc_hi)} & {ci(r.g3_auc, r.g3_auc_lo, r.g3_auc_hi)} & {dd} & {r.brier:.3f} \\\\")
tr9 += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_duke_radiomics", "\n".join(tr9))
pgf("duke_radiomics", pd.DataFrame({"label": [nm[d] for d in e9.index], "y": np.arange(len(e9))[::-1],
                                    "macro": e9.macro_auc, "macro_em": e9.macro_auc - e9.macro_auc_lo,
                                    "macro_ep": e9.macro_auc_hi - e9.macro_auc, "g3": e9.g3_auc,
                                    "g3_em": e9.g3_auc - e9.g3_auc_lo, "g3_ep": e9.g3_auc_hi - e9.g3_auc}))
for d_, k in [("clinical", "Clin"), ("radiomics", "Rad"), ("fusion", "Fus")]:
    mac(f"Duke{k}Auc", e9.loc[d_, "macro_auc"], "{:.3f}")
    mac(f"Duke{k}AucLo", e9.loc[d_, "macro_auc_lo"], "{:.3f}")
    mac(f"Duke{k}AucHi", e9.loc[d_, "macro_auc_hi"], "{:.3f}")
    mac(f"Duke{k}GThree", e9.loc[d_, "g3_auc"], "{:.3f}")
for d_, k in [("radiomics", "Rad"), ("fusion", "Fus")]:
    mac(f"Duke{k}Delta", e9.loc[d_, "d_macro_auc"], "{:+.3f}")
    mac(f"Duke{k}DeltaLo", e9.loc[d_, "d_macro_auc_lo"], "{:+.3f}")
    mac(f"Duke{k}DeltaHi", e9.loc[d_, "d_macro_auc_hi"], "{:+.3f}")
mac("NDukeRad", int(e9.loc["clinical", "n"]), "{:d}")

# ------------------------------------------------------------------ sample size (R7 / E10)
ss = json.load(open(RES / "sample_size.json"))
sp = pd.read_csv(RES / "e10_sample_size_pairs.csv")
tss = ["\\begin{tabular}{lrrrrr}", "\\toprule",
       "Sub-model & Share of patients & Anticipated $R^2_{CS}$ & Max $R^2_{CS}$ & $n$ (criterion i) & $n$ (criterion ii) \\\\", "\\midrule"]
for _, r in sp.iterrows():
    tss.append(f"{r.pair} & {r.prop_pair:.3f} & {r.r2cs:.3f} & {r.max_r2cs:.3f} & {np.ceil(r.n_crit1):.0f} & {np.ceil(r.n_crit2):.0f} \\\\")
tss += ["\\midrule", f"Criterion (iii): each grade prevalence $\\pm$0.05 & & & & \\multicolumn{{2}}{{r}}{{{ss['n_crit3']:.0f}}} \\\\",
        f"Required (maximum) / available & & & & \\multicolumn{{2}}{{r}}{{{ss['n_required']:.0f} / {ss['n_available']}}} \\\\",
        "\\bottomrule", "\\end{tabular}"]
save_tab("tab_samplesize", "\n".join(tss))
mac("SSRequired", ss["n_required"], "{:.0f}")
mac("SSAvailable", ss["n_available"], "{:d}")
mac("SSParams", ss["n_params"], "{:d}")
mac("SSMet", "met" if ss["met"] else "not met", "{}")

# ------------------------------------------------------------------ Ljubljana + hyper-params + run info
lj = pd.read_csv(RES / "e8_ljubljana.csv")
t10 = ["\\begin{tabular}{lrrrr}", "\\toprule", "Model & $n$ & Macro-AUC (SD over repeats) & Macro-F1 & G3-AUC \\\\", "\\midrule"]
for _, r in lj.iterrows():
    t10.append(f"{LABELS[r.model]} & {r.n} & {r.macro_auc:.3f} ({r.macro_auc_sd:.3f}) & {r.macro_f1:.3f} & {r.g3_auc:.3f} \\\\")
t10 += ["\\bottomrule", "\\end{tabular}"]
save_tab("tab_ljubljana", "\n".join(t10))
mac("LjBest", lj[lj.model != "majority"].macro_auc.max(), "{:.3f}")
mac("NLj", int(lj.n.iloc[0]), "{:d}")

cfg = yaml.safe_load(open(ROOT / "configs" / "experiment.yaml"))
mac("Repeats", cfg["cv"]["repeats"], "{:d}")
mac("Folds", cfg["cv"]["outer_folds"], "{:d}")
mac("InnerFolds", cfg["cv"]["inner_folds"], "{:d}")
mac("Boot", cfg["bootstrap"], "{:d}")
mac("Seed", cfg["seed"], "{:d}")
mac("TransportBoot", cfg["transport_boot"], "{:d}")
mac("RadRepeats", cfg["radiomics"]["repeats"], "{:d}")

# ------------------------------------------------------------------ S6: transport shifts under each anchor
for ak, K in [("saudi_durrani2025", "B")]:
    _kb = tr[(tr.anchor == ak) & (tr.model == "mlr")].set_index("cohort")
    _shb = 100 * (_kb.rw_g3 - _kb.obs_g3)
    mac(f"ShiftMin{K}", _shb.min(), "{:+.1f}")
    mac(f"ShiftMax{K}", _shb.max(), "{:+.1f}")
    mac(f"RwGThree{K}Min", 100 * _kb.rw_g3.min(), "{:.1f}")
    mac(f"RwGThree{K}Max", 100 * _kb.rw_g3.max(), "{:.1f}")
    mac(f"PredGThreeMet{K}", 100 * trow(ak, "METABRIC").pred_g3, "{:.1f}")

# ------------------------------------------------------------------ S7: multinomial calibration
pr_ = pd.read_csv(RES / "e2_per_repeat.csv")
tmc = ["\\begin{tabular}{llrrrr}", "\\toprule",
       "Model & Setting & Intercept G2 vs G1 & Intercept G3 vs G1 & Slope G2 vs G1 & Slope G3 vs G1 \\\\", "\\midrule"]
for m in ["mlr", "ordinal", "xgb"]:
    r = e2.loc[m]
    tmc.append(f"{LABELS[m]} & METABRIC (internal CV) & {r.mcal_int_g2:+.2f} & {r.mcal_int_g3:+.2f} & {r.mcal_slope_g2:.2f} & {r.mcal_slope_g3:.2f} \\\\")
    for tgt in ["MSK-2018", "Duke MRI"]:
        r = ext[(ext.features == "full") & (ext.target == tgt) & (ext.model == m)].iloc[0]
        tmc.append(f"{LABELS[m]} & {tgt} (external) & {r.mcal_int_g2:+.2f} & {r.mcal_int_g3:+.2f} & {r.mcal_slope_g2:.2f} & {r.mcal_slope_g3:.2f} \\\\")
    tmc.append("\\addlinespace")
save_tab("tab_mcal", "\n".join(tmc[:-1] + ["\\bottomrule", "\\end{tabular}"]))
for tgt, K in [("MSK-2018", "Msk"), ("Duke MRI", "Duke")]:
    r = ext[(ext.features == "full") & (ext.target == tgt) & (ext.model == "mlr")].iloc[0]
    mac(f"McalIntGThree{K}", r.mcal_int_g3, "{:+.2f}")
    mac(f"McalIntGTwo{K}", r.mcal_int_g2, "{:+.2f}")
    mac(f"McalSlopeGThree{K}", r.mcal_slope_g3, "{:.2f}")
    mac(f"McalSlopeGTwo{K}", r.mcal_slope_g2, "{:.2f}")
mac("McalSlopeGThreeInt", e2.loc["mlr", "mcal_slope_g3"], "{:.2f}")
mac("McalSlopeGTwoInt", e2.loc["mlr", "mcal_slope_g2"], "{:.2f}")
mc = pd.read_csv(RES / "e5_curves_multiclass.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
for ax, k in zip(axes, [1, 2, 3]):
    for s_, col in [("METABRIC (internal CV)", C1), ("MSK-2018 (external)", C2), ("Duke MRI (external)", C3)]:
        c = mc[(mc.model == "mlr") & (mc.set == s_) & (mc.grade == k)]
        ax.plot(c.p, c.obs, color=col, lw=2, label=s_)
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Grade {k}", fontsize=7.5, color=INK)
    ax.set_xlabel(f"Predicted P(grade {k})")
axes[0].set_ylabel("Observed proportion (LOWESS)")
axes[0].legend(fontsize=6.5, loc="upper left")
fig.tight_layout()
savefig(fig, "fig_calibration_multiclass")

# ------------------------------------------------------------------ S4: fitted coefficients, worked example, calculator
co = pd.read_csv(RES / "e11_lr_coefficients.csv")
minfo = json.load(open(RES / "e11_model.json"))
tn = {"(intercept)": "Intercept", "(cut-point)": "Cut-point", "age": "Age (per year)", "postmeno": "Post-menopausal",
      "er": "ER positive", "pr": "PR positive", "her2": "HER2 positive", "hist_ilc": "Lobular (vs ductal/NST)",
      "hist_mixed": "Mixed ductal--lobular (vs ductal/NST)", "hist_other": "Other special type (vs ductal/NST)",
      "t_cat": "T category (1, 2, 3)", "n_pos": "Node positive"}


def cc_(r):
    return f"{r.coefficient:+.4f} ({r.lo:+.3f}, {r.hi:+.3f})"


for fs in ["full", "core"]:
    g = co[(co.features == fs) & (co.model == "mlr")]
    tc = ["\\begin{tabular}{lrrr}", "\\toprule", "Term & Grade 1 & Grade 2 & Grade 3 \\\\", "\\midrule"]
    for t in g.term.drop_duplicates():
        tc.append(f"{tn[t]} & " + " & ".join(cc_(g[(g.term == t) & (g["class"] == f"G{k}")].iloc[0]) for k in (1, 2, 3)) + " \\\\")
    pv = minfo["models"][f"{fs}|mlr"]["train_prevalence"]
    tc += ["\\midrule", "METABRIC grade prevalence & " + " & ".join(f"{v:.4f}" for v in pv) + " \\\\", "\\bottomrule", "\\end{tabular}"]
    save_tab(f"tab_coefficients_{fs}", "\n".join(tc))
tco = ["\\begin{tabular}{lrr}", "\\toprule", "Term & Full feature set & Core feature set \\\\", "\\midrule"]
go = co[co.model == "ordinal"]
for cls, t in go[["class", "term"]].drop_duplicates().itertuples(index=False):
    cells = []
    for fs in ["full", "core"]:
        r = go[(go.features == fs) & (go["class"] == cls) & (go.term == t)]
        cells.append(cc_(r.iloc[0]) if len(r) else "--")
    lab = f"Cut-point {cls.replace('|', ' $|$ ')}" if t == "(cut-point)" else tn[t]
    tco.append(f"{lab} & " + " & ".join(cells) + " \\\\")
save_tab("tab_coefficients_ordinal", "\n".join(tco + ["\\bottomrule", "\\end{tabular}"]))
ex = minfo["worked_example"]
hn = {"idc": "ductal/NST", "ilc": "lobular", "mixed": "mixed ductal--lobular", "other": "other special type"}
pm = lambda v: "positive" if v else "negative"  # noqa: E731
mac("ExampleText", f"a {ex['age']}-year-old {'post' if ex['postmeno'] else 'pre'}-menopausal woman with an ER-{pm(ex['er'])}, "
    f"PR-{pm(ex['pr'])}, HER2-{pm(ex['her2'])}, {hn[ex['histo']]} tumour, T{ex['t_cat']}, node-{pm(ex['n_pos'])}", "{}")
pex = minfo["models"]["full|mlr"]["example_p"]
for k, K in enumerate(["One", "Two", "Three"]):
    mac(f"ExampleG{K}", 100 * pex[k], "{:.1f}")
from bcgrade.models import prior_shift  # noqa: E402
_tp = minfo["models"]["full|mlr"]["train_prevalence"]
_loc = [SA["grade"][1], SA["grade"][2], SA["grade"][3]]
_loc = [v / sum(_loc) for v in _loc]
pup = prior_shift(pex, _tp, _loc)[0]
for k, K in enumerate(["One", "Two", "Three"]):
    mac(f"ExampleUpdG{K}", 100 * pup[k], "{:.1f}")
mac("MlrPenaltyC", minfo["models"]["full|mlr"]["params"]["clf__C"], "{}")

calc = {fs: {"terms": minfo["models"][f"{fs}|mlr"]["terms"], "prev": minfo["models"][f"{fs}|mlr"]["train_prevalence"],
             "coef": {k: co[(co.features == fs) & (co.model == "mlr") & (co["class"] == k)].set_index("term").coefficient.to_dict()
                      for k in ["G1", "G2", "G3"]}} for fs in ["full", "core"]}
HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Breast cancer grade probability calculator (research use)</title>
<style>
body{font:15px/1.45 system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#0b0b0b}
h1{font-size:1.3rem} fieldset{border:1px solid #c9c8c4;border-radius:6px;margin:1rem 0;padding:.8rem 1rem}
label{display:inline-block;min-width:13rem;margin:.2rem 0} input,select{font:inherit;padding:.15rem .3rem}
table{border-collapse:collapse;margin-top:.6rem} td,th{padding:.3rem .8rem;border-bottom:1px solid #e4e3df;text-align:right}
th:first-child,td:first-child{text-align:left} .note{color:#52514e;font-size:.9rem} .warn{background:#fff4e5;padding:.6rem .8rem;border-radius:6px}
</style></head><body>
<h1>Breast cancer histological grade: probability from routine variables</h1>
<p class="warn"><strong>Research tool.</strong> For imputation, quality assurance and benchmarking. It does not replace
histological grading and must not guide the treatment of an individual patient.</p>
<fieldset><legend>Patient</legend>
<label>Feature set</label><select id="fs"><option value="full">Full (8 predictors)</option><option value="core">Core (5 predictors)</option></select><br>
<label>Age at diagnosis (years)</label><input id="age" type="number" value="__AGE__" min="18" max="100"><br>
<label>ER</label><select id="er"><option value="1">positive</option><option value="0">negative</option></select><br>
<label>PR</label><select id="pr"><option value="1">positive</option><option value="0">negative</option></select><br>
<label>HER2</label><select id="her2"><option value="0">negative</option><option value="1">positive</option></select><br>
<label>Histological type</label><select id="histo"><option value="idc">ductal / no special type</option><option value="ilc">lobular</option><option value="mixed">mixed ductal-lobular</option><option value="other">other special type</option></select><br>
<span class="fullonly"><label>Menopausal status</label><select id="postmeno"><option value="1">post-menopausal</option><option value="0">pre-/peri-menopausal</option></select><br>
<label>T category</label><select id="t_cat"><option value="1">T1 (&le;20 mm)</option><option value="2">T2 (21-50 mm)</option><option value="3">T3 or T4</option></select><br>
<label>Regional nodes</label><select id="n_pos"><option value="0">negative</option><option value="1">any positive</option></select></span>
</fieldset>
<fieldset><legend>Local grade distribution (optional intercept update), %</legend>
<label>Grade 1 / 2 / 3</label><input id="l1" type="number" step="0.1" style="width:5rem"> <input id="l2" type="number" step="0.1" style="width:5rem"> <input id="l3" type="number" step="0.1" style="width:5rem">
<p class="note">Enter all three shares, or only the grade-3 share (grades 1 and 2 then keep their METABRIC ratio). The update adds
log(local share / METABRIC share) to each grade's intercept: exact if only the grade prevalence differs between settings,
otherwise an approximation. Re-estimate the intercepts on local patient data when you can.</p></fieldset>
<table><thead><tr><th></th><th>Grade 1</th><th>Grade 2</th><th>Grade 3</th></tr></thead><tbody>
<tr><td>METABRIC scale</td><td id="p1"></td><td id="p2"></td><td id="p3"></td></tr>
<tr><td>Intercept-updated</td><td id="u1"></td><td id="u2"></td><td id="u3"></td></tr>
<tr><td class="note">METABRIC prevalence</td><td id="t1" class="note"></td><td id="t2" class="note"></td><td id="t3" class="note"></td></tr></tbody></table>
<p class="note">Multinomial logistic regression developed in METABRIC (coefficients generated from
<code>results/e11_lr_coefficients.csv</code> by <code>experiments/report.py</code>; do not edit by hand). All inputs are required.</p>
<script>
const M = __MODEL__;
const $ = id => document.getElementById(id);
function run(){
  const fs = $("fs").value, m = M[fs];
  document.querySelectorAll(".fullonly").forEach(e => e.style.display = fs === "full" ? "" : "none");
  const h = $("histo").value;
  const x = {age:+$("age").value, er:+$("er").value, pr:+$("pr").value, her2:+$("her2").value, postmeno:+$("postmeno").value,
             t_cat:+$("t_cat").value, n_pos:+$("n_pos").value, hist_ilc:+(h==="ilc"), hist_mixed:+(h==="mixed"), hist_other:+(h==="other")};
  const eta = ["G1","G2","G3"].map(k => m.terms.reduce((a,t) => a + m.coef[k][t]*x[t], m.coef[k]["(intercept)"]));
  const mx = Math.max(...eta), e = eta.map(v => Math.exp(v-mx)), s = e.reduce((a,b)=>a+b), p = e.map(v => v/s);
  p.forEach((v,i) => { $("p"+(i+1)).textContent = (100*v).toFixed(1)+"%"; $("t"+(i+1)).textContent = (100*m.prev[i]).toFixed(1)+"%"; });
  let l = [$("l1").value, $("l2").value, $("l3").value].map(v => v === "" ? null : +v/100), ok = false;
  if (l[0] === null && l[1] === null && l[2] !== null) { const r = (1-l[2])/(m.prev[0]+m.prev[1]); l = [m.prev[0]*r, m.prev[1]*r, l[2]]; }
  if (l.every(v => v !== null && v > 0) && Math.abs(l[0]+l[1]+l[2]-1) < 0.011) ok = true;
  const q = ok ? p.map((v,i) => v*l[i]/m.prev[i]) : null, qs = ok ? q.reduce((a,b)=>a+b) : 1;
  [1,2,3].forEach(i => $("u"+i).textContent = ok ? (100*q[i-1]/qs).toFixed(1)+"%" : "–");
}
document.querySelectorAll("input,select").forEach(e => e.addEventListener("input", run)); run();
</script></body></html>
"""
(ROOT / "tools").mkdir(exist_ok=True)
(ROOT / "tools" / "grade_calculator.html").write_text(
    HTML.replace("__MODEL__", json.dumps(calc)).replace("__AGE__", str(ex["age"])))

# ------------------------------------------------------------------ S11: utility of grade imputation
from bcgrade.utility import METHOD_LABELS, METHODS  # noqa: E402
im = pd.read_csv(RES / "e12_imputation.csv")
iminfo = json.load(open(RES / "e12_info.json"))
mech_lab = {"mcar": "MCAR", "mar": "MAR (older, ER+)", "mnar": "MNAR (lower grade)"}
im["scen"] = im.mechanism.map(mech_lab) + ", " + (100 * im.rate).round().astype(int).astype(str) + "\\%"


def imp_table(sub, name, terms):
    tl = {"g2_vs_g1": "G2 vs G1", "g3_vs_g1": "G3 vs G1"}
    t = ["\\begin{tabular}{lll" + "r" * 7 + "}", "\\toprule",
         "Masking & Strategy & HR & Bias, log HR (MCSE) & HR ratio & Empirical SE & RMSE & Coverage & C-index & NPI group agreement ($\\kappa_w$) \\\\", "\\midrule"]
    for sc, g in sub.groupby("scen", sort=False):
        for term in terms:
            for m in METHODS:
                r = g[(g.method == m) & (g.term == term)].iloc[0]
                if m == "full":
                    t.append(f"{sc} & {METHOD_LABELS[m]} & {tl[term]} & 0 (ref.; HR {np.exp(r.mean_loghr):.2f}) & 1.00 & {r.mean_se:.3f} & -- & -- & {r.c_index:.3f} & -- \\\\")
                else:
                    ag = "--" if pd.isna(r.npi_agree) else f"{100*r.npi_agree:.1f}\\% ({r.npi_kappa:.2f})"
                    t.append(f" & {METHOD_LABELS[m]} & {tl[term]} & {r.bias:+.3f} ({r.bias_mcse:.3f}) & {np.exp(r.bias):.2f} & {r.emp_se:.3f} & "
                             f"{r.rmse:.3f} & {100*r.coverage:.1f}\\% & {r.c_index:.3f} & {ag} \\\\")
        t.append("\\addlinespace")
    save_tab(name, "\n".join(t[:-1] + ["\\bottomrule", "\\end{tabular}"]))


# main-text table: grade 3 vs grade 1, 40% masked, the columns the text uses
tm = ["\\begin{tabular}{llrrrr}", "\\toprule",
      "Masking & Strategy & Bias, log HR (MCSE) & HR ratio & RMSE & NPI group agreement ($\\kappa_w$) \\\\", "\\midrule"]
for sc, g in im[im.rate == 0.4].groupby("scen", sort=False):
    for k, m in enumerate(mm for mm in METHODS if mm != "full"):
        r = g[(g.method == m) & (g.term == "g3_vs_g1")].iloc[0]
        ag = "--" if pd.isna(r.npi_agree) else f"{100*r.npi_agree:.0f}\\% ({r.npi_kappa:.2f})"
        tm.append(f"{sc if k == 0 else ''} & {METHOD_LABELS[m]} & {r.bias:+.3f} ({r.bias_mcse:.3f}) & {np.exp(r.bias):.2f} & {r.rmse:.3f} & {ag} \\\\")
    tm.append("\\addlinespace")
save_tab("tab_imputation", "\n".join(tm[:-1] + ["\\bottomrule", "\\end{tabular}"]))
imp_table(im, "tab_imputation_full", ["g2_vs_g1", "g3_vs_g1"])
ix = im.set_index(["mechanism", "rate", "method", "term"])
mac("ImpN", iminfo["n"], "{:d}")
mac("ImpEvents", iminfo["events"], "{:d}")
mac("ImpReps", iminfo["reps"], "{:d}")
mac("ImpM", iminfo["m"], "{:d}")
mac("ImpFollowUp", iminfo["median_followup_months"] / 12, "{:.1f}")
mac("ImpFullHrGThree", np.exp(iminfo["full_loghr"][1]), "{:.2f}")
mac("ImpFullHrGThreeLo", np.exp(iminfo["full_loghr"][1] - 1.96 * iminfo["full_se"][1]), "{:.2f}")
mac("ImpFullHrGThreeHi", np.exp(iminfo["full_loghr"][1] + 1.96 * iminfo["full_se"][1]), "{:.2f}")
mac("ImpFullHrGTwo", np.exp(iminfo["full_loghr"][0]), "{:.2f}")
mac("ImpFullC", iminfo["full_c"], "{:.3f}")
for meth, K in [("cc", "Cc"), ("assume_g2", "GTwo"), ("lr_single", "LrSingle"), ("lr_mi", "LrMi"), ("mi_outcome", "MiOut")]:
    for mech, rate, S_ in [("mcar", 0.4, "Mcar"), ("mar", 0.4, "Mar"), ("mnar", 0.4, "Mnar"), ("mcar", 0.6, "McarHigh")]:
        r = ix.loc[(mech, rate, meth, "g3_vs_g1")]
        mac(f"Imp{K}{S_}Bias", r.bias, "{:+.3f}")
        mac(f"Imp{K}{S_}HrRatio", np.exp(r.bias), "{:.2f}")
        mac(f"Imp{K}{S_}Cov", 100 * r.coverage, "{:.0f}")
        mac(f"Imp{K}{S_}Rmse", r.rmse, "{:.3f}")
        mac(f"Imp{K}{S_}C", r.c_index, "{:.3f}")
        if meth != "cc":
            mac(f"Imp{K}{S_}Agree", 100 * r.npi_agree, "{:.0f}")
g3 = im[(im.term == "g3_vs_g1") & (im.method != "full")]
best = g3.loc[g3.groupby("scen").rmse.idxmin()]
mac("ImpBestRmseMethods", "; ".join(sorted({METHOD_LABELS[m].split(" (")[0] for m in best.method})), "{}")
mac("ImpNBestMiOut", int((best.method == "mi_outcome").sum()), "{:d}")
mac("ImpNBestLr", int(best.method.isin(["lr_mi", "lr_single"]).sum()), "{:d}")
mac("ImpNBestCc", int((best.method == "cc").sum()), "{:d}")
mac("ImpNScen", int(g3.scen.nunique()), "{:d}")
_a = g3[g3.method.isin(["lr_mi", "lr_single", "assume_g2"])]
mac("ImpNoOutcomeBiasMin", _a[_a.method == "lr_mi"].bias.min(), "{:+.2f}")
mac("ImpNoOutcomeBiasMax", _a[_a.method == "lr_mi"].bias.max(), "{:+.2f}")
mac("ImpMiOutBiasAbsMax", g3[g3.method == "mi_outcome"].bias.abs().max(), "{:.2f}")
mac("ImpCcBiasAbsMaxMcarMar", g3[(g3.method == "cc") & (g3.mechanism != "mnar")].bias.abs().max(), "{:.2f}")
_o = g3[g3.method.isin(["cc", "assume_g2", "lr_single", "mi_outcome"])]
mac("ImpOtherBiasAbsMax", _o.bias.abs().max(), "{:.2f}")
_l = g3[g3.method == "lr_mi"]
mac("ImpLrMiHrRatioMin", np.exp(_l.bias.min()), "{:.2f}")
mac("ImpLrMiHrRatioMax", np.exp(_l.bias.max()), "{:.2f}")
mac("ImpLrMiAttenuates", "attenuated" if (_l.bias + 1.96 * _l.bias_mcse < 0).all() else "did not consistently attenuate", "{}")
_s1 = g3[g3.method == "lr_single"].npi_agree
_s2 = g3[g3.method.isin(["assume_g2", "lr_mi", "mi_outcome"])].npi_agree
mac("ImpAgreeSingleMin", 100 * _s1.min(), "{:.0f}")
mac("ImpAgreeSingleMax", 100 * _s1.max(), "{:.0f}")
mac("ImpAgreeOtherMin", 100 * _s2.min(), "{:.0f}")
mac("ImpAgreeOtherMax", 100 * _s2.max(), "{:.0f}")
mac("ImpSingleBestAgree", "more often" if _s1.min() > _s2.max() else "about as often", "{}")
mac("ImpRmseMiOutMcar", ix.loc[("mcar", 0.4, "mi_outcome", "g3_vs_g1")].rmse, "{:.2f}")
mac("ImpRmseCcMcar", ix.loc[("mcar", 0.4, "cc", "g3_vs_g1")].rmse, "{:.2f}")

scens = list(dict.fromkeys(im.scen))
fig, axes = plt.subplots(1, len(scens), figsize=(7.6, 2.5), sharey=True, sharex=True)
ms_ = [m for m in METHODS if m != "full"]
yy = np.arange(len(ms_))[::-1]
for ax, sc in zip(axes, scens):
    for term, col, off, lab in [("g2_vs_g1", C1, 0.14, "Grade 2 vs 1"), ("g3_vs_g1", C2, -0.14, "Grade 3 vs 1")]:
        g = im[(im.scen == sc) & (im.term == term)].set_index("method").loc[ms_]
        ax.errorbar(g.bias, yy + off, xerr=1.96 * g.bias_mcse, fmt="o", ms=3.6, color=col, elinewidth=1.2, label=lab)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_title(sc.replace("\\%", "%"), fontsize=7, color=INK)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yy, ["Complete case", "Assume grade 2", "LR, single", "LR, MI (no outcome)", "MI with outcome"])
axes[0].legend(fontsize=6.2, loc="lower left")
fig.supxlabel("Bias in log hazard ratio versus the full-data estimate (mean, 95% Monte-Carlo interval)", fontsize=8)
fig.tight_layout()
savefig(fig, "fig_imputation")

# ------------------------------------------------------------------ S12: grade-2 re-stratification (exploratory)
g2 = pd.read_csv(RES / "e13_grade2.csv")
g2i = json.load(open(RES / "e13_info.json"))
km = pd.read_csv(RES / "e13_km.csv")
tg = ["\\begin{tabular}{p{5.2cm}p{6.4cm}rr}", "\\toprule", "Contrast & Adjustment & HR (95\\% CI) & $p$ \\\\", "\\midrule"]
for _, r in g2.iterrows():
    pv = "$<$0.001" if r.p < 0.001 else f"{r.p:.3f}"
    tg.append(f"{r.contrast} & {r.adjustment} & {r.hr:.2f} ({r.lo:.2f}--{r.hi:.2f}) & {pv} \\\\")
save_tab("tab_grade2", "\n".join(tg + ["\\bottomrule", "\\end{tabular}"]))
gx = g2.set_index(["contrast", "adjustment"])
for adj, K in [("unadjusted", "Unadj"), ("tumour size + node stage (NPI components other than grade)", "Npi"),
               ("age, tumour size, node stage, ER, HER2", "Full")]:
    r = gx.loc[("High vs low predicted P(grade 3)", adj)]
    mac(f"GTwoHr{K}", r.hr, "{:.2f}")
    mac(f"GTwoHr{K}Lo", r.lo, "{:.2f}")
    mac(f"GTwoHr{K}Hi", r.hi, "{:.2f}")
mac("GTwoN", g2i["n"], "{:d}")
mac("GTwoEvents", g2i["events"], "{:d}")
mac("GTwoNHigh", g2i["n_high"], "{:d}")
mac("GTwoPctHigh", 100 * g2i["n_high"] / g2i["n"], "{:.0f}")
mac("GTwoCut", g2i["cut"], "{:.2f}")
mac("GTwoBcssLow", 100 * g2i["bcss10"]["low"], "{:.0f}")
mac("GTwoBcssHigh", 100 * g2i["bcss10"]["high"], "{:.0f}")
mac("GOneBcss", 100 * g2i["bcss10"]["grade1"], "{:.0f}")
mac("GThreeBcss", 100 * g2i["bcss10"]["grade3"], "{:.0f}")
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for grp, col, ls, lw, lab in [("grade1", INK2, (0, (2, 2)), 1.0, "Histological grade 1"), ("low", C1, "-", 2, "Grade 2, low predicted P(G3)"),
                              ("high", C2, "-", 2, "Grade 2, high predicted P(G3)"), ("grade3", INK2, (0, (5, 2)), 1.0, "Histological grade 3")]:
    k = km[(km.group == grp) & (km.time <= 240)]
    ax.step(np.r_[0, k.time], np.r_[1, k.surv], where="post", color=col, ls=ls, lw=lw, label=lab)
ax.set_xlim(0, 240)
ax.set_ylim(0.4, 1.0)
ax.set_xticks(range(0, 241, 60), [str(v // 12) for v in range(0, 241, 60)])
ax.set_xlabel("Years since diagnosis")
ax.set_ylabel("Breast-cancer-specific survival")
ax.legend(fontsize=6.5, loc="lower left")
savefig(fig, "fig_grade2_km")

# ------------------------------------------------------------------ S13: pooled development, IECV
ie = pd.read_csv(RES / "e14_iecv.csv")
ti = ["\\begin{tabular}{lllrrrrr}", "\\toprule",
      "Held-out cohort & Development data & $n$ dev / test & Macro-AUC (95\\% CI) & ORC (95\\% CI) & $\\Delta$ macro-AUC vs METABRIC only (95\\% CI) & Cal. intercept (G3) & Cal. slope (G3) \\\\", "\\midrule"]
for tgt, g in ie.groupby("target", sort=False):
    for _, r in g.iterrows():
        dd = "--" if "d_macro_auc" not in r or pd.isna(r.get("d_macro_auc")) else f"{r.d_macro_auc:+.3f} ({r.d_macro_auc_lo:+.3f}, {r.d_macro_auc_hi:+.3f})"
        ti.append(f"{tgt} & {r.train.replace('+', ' + ')} & {r.n_train} / {r.n} & {ci(r.macro_auc, r.macro_auc_lo, r.macro_auc_hi)} & "
                  f"{ci(r.orc, r.orc_lo, r.orc_hi)} & {dd} & {r.g3_cal_int:+.2f} & {r.g3_cal_slope:.2f} \\\\")
    ti.append("\\addlinespace")
save_tab("tab_iecv", "\n".join(ti[:-1] + ["\\bottomrule", "\\end{tabular}"]))
iex = ie.set_index(["target", "design"])
PL, MO = "IECV pooled (cohort intercepts)", "METABRIC only (frozen)"
for tgt, K in [("MSK-2018", "Msk"), ("Duke MRI", "Duke"), ("METABRIC", "Met")]:
    r = iex.loc[(tgt, PL)]
    mac(f"Iecv{K}Auc", r.macro_auc, "{:.3f}")
    mac(f"Iecv{K}CalInt", r.g3_cal_int, "{:+.2f}")
    mac(f"Iecv{K}CalSlope", r.g3_cal_slope, "{:.2f}")
    if (tgt, MO) in iex.index:
        mac(f"Iecv{K}Delta", r.d_macro_auc, "{:+.3f}")
        mac(f"Iecv{K}DeltaLo", r.d_macro_auc_lo, "{:+.3f}")
        mac(f"Iecv{K}DeltaHi", r.d_macro_auc_hi, "{:+.3f}")
        mac(f"Frozen{K}CalInt", iex.loc[(tgt, MO), "g3_cal_int"], "{:+.2f}")
im_ = pd.read_csv(RES / "e14_meta.csv").set_index("quantity")
mac("IecvPoolAuc", im_.loc["macro_auc", "est"], "{:.2f}")
mac("IecvPoolAucPiLo", im_.loc["macro_auc", "pi_lo"], "{:.2f}")
mac("IecvPoolAucPiHi", im_.loc["macro_auc", "pi_hi"], "{:.2f}")
mac("IecvPoolCalInt", im_.loc["g3_cal_int", "est"], "{:+.2f}")
mac("IecvPoolCalIntPiLo", im_.loc["g3_cal_int", "pi_lo"], "{:+.2f}")
mac("IecvPoolCalIntPiHi", im_.loc["g3_cal_int", "pi_hi"], "{:+.2f}")
ssp = json.load(open(RES / "sample_size_pooled.json"))
mac("SSPooledRequired", ssp["n_required"], "{:.0f}")
mac("SSPooledAvailable", ssp["n_available"], "{:d}")
mac("SSPooledParams", ssp["n_params"], "{:d}")
mac("SSPooledMet", "met" if ssp["met"] else "not met", "{}")
spp = pd.read_csv(RES / "e14_sample_size_pairs.csv")
tsp = ["\\begin{tabular}{lrrrrr}", "\\toprule",
       "Sub-model & Share of patients & Anticipated $R^2_{CS}$ & Max $R^2_{CS}$ & $n$ (criterion i) & $n$ (criterion ii) \\\\", "\\midrule"]
for _, r in spp.iterrows():
    tsp.append(f"{r.pair} & {r.prop_pair:.3f} & {r.r2cs:.3f} & {r.max_r2cs:.3f} & {np.ceil(r.n_crit1):.0f} & {np.ceil(r.n_crit2):.0f} \\\\")
tsp += ["\\midrule", f"Required (maximum) / available & & & & \\multicolumn{{2}}{{r}}{{{ssp['n_required']:.0f} / {ssp['n_available']}}} \\\\",
        "\\bottomrule", "\\end{tabular}"]
save_tab("tab_samplesize_pooled", "\n".join(tsp))

# ------------------------------------------------------------------ S14: transport sensitivity (PSA, subtype raking, Gulf)
psa = pd.read_csv(RES / "e7_psa.csv")
mac("PsaDraws", int(psa.draws.iloc[0]), "{:,d}")
mac("NPsaAnchors", psa.anchor.nunique(), "{:d}")
mac("NPsaAnchorsNew", psa[psa.role == "s14"].anchor.nunique(), "{:d}")
tp = ["\\begin{tabular}{lllrrlll}", "\\toprule",
      "Published series & Raking & Open cohort & ESS & Observed & Re-weighted (95\\% interval) & "
      "Predicted (95\\% interval) & Published \\\\", "\\midrule"]
for (ak, lab), g in psa.groupby(["anchor", "anchor_label"], sort=False):
    first = True
    for _, r in g.iterrows():
        tp.append(f"{lab if first else ''} & {'ER, PR, HER2 margins' if r.scheme == 'margins' else 'HR$\\times$HER2 subtype'} & "
                  f"{r.cohort} & {r.ess:.0f} & {pct(r.obs_g3)} & {pct(r.rw_g3)} ({pct(r.rw_g3_lo)}--{pct(r.rw_g3_hi)}) & "
                  f"{pct(r.pred_g3)} ({pct(r.pred_g3_lo)}--{pct(r.pred_g3_hi)}) & {pct(r.pub_g3) if first else ''} \\\\")
        first = False
    tp.append("\\addlinespace")
save_tab("tab_psa", "\n".join(tp[:-1] + ["\\bottomrule", "\\end{tabular}"]))
px = psa.set_index(["anchor", "cohort", "scheme"])
for ak, K in [("saudi_kussaibi2021", "Dam"), ("saudi_durrani2025", "Riy")]:
    r = px.loc[(ak, "METABRIC", "margins")]
    mac(f"Psa{K}Rw", 100 * r.rw_g3, "{:.1f}")
    mac(f"Psa{K}RwLo", 100 * r.rw_g3_lo, "{:.1f}")
    mac(f"Psa{K}RwHi", 100 * r.rw_g3_hi, "{:.1f}")
    mac(f"Psa{K}Pub", 100 * r.pub_g3, "{:.1f}")
    mac(f"Psa{K}Gap", 100 * r.gap_med, "{:+.1f}")
    mac(f"Psa{K}GapLo", 100 * r.gap_lo, "{:+.1f}")
    mac(f"Psa{K}GapHi", 100 * r.gap_hi, "{:+.1f}")
r, r2 = px.loc[("saudi_kussaibi2021", "METABRIC", "subtype")], px.loc[("saudi_kussaibi2021", "METABRIC", "margins")]
mac("PsaDamSubRw", 100 * r.rw_g3, "{:.1f}")
mac("PsaDamSubRwLo", 100 * r.rw_g3_lo, "{:.1f}")
mac("PsaDamSubRwHi", 100 * r.rw_g3_hi, "{:.1f}")
both = psa.pivot_table(index=["anchor", "cohort"], columns="scheme", values="rw_g3").dropna()
mac("SubtypeMaxDiff", 100 * (both.subtype - both.margins).abs().max(), "{:.1f}")
mac("NSubtypeAnchors", both.index.get_level_values(0).nunique(), "{:d}")
met = psa[psa.cohort == "METABRIC"]
mac("PsaMetAbove", int((met.gap_hi < 0).sum()), "{:d}")  # published minus re-weighted, both drawn
mac("PsaMetRows", len(met), "{:d}")
mac("PsaMetRwMin", 100 * met.rw_g3.min(), "{:.0f}")
mac("PsaMetRwMax", 100 * met.rw_g3.max(), "{:.0f}")
mac("PsaPubMin", 100 * psa.pub_g3.min(), "{:.0f}")
mac("PsaPubMax", 100 * psa.pub_g3.max(), "{:.0f}")
dk = psa[psa.cohort == "Duke MRI"]
mac("PsaDukeRwMin", 100 * dk.rw_g3.min(), "{:.0f}")
mac("PsaDukeRwMax", 100 * dk.rw_g3.max(), "{:.0f}")
mac("PsaDukeBelow", int((dk.gap_lo > 0).sum()), "{:d}")
mac("PsaDukeRows", len(dk), "{:d}")
ps14 = pd.read_csv(RES / "e7_pooled_s14.csv").set_index("quantity")
for q, K in [("g3_saudi_s14", "Saudi"), ("g3_gulf_s14", "Gulf")]:
    mac(f"Pool{K}Ext", 100 * ps14.loc[q, "pooled"], "{:.1f}")
    mac(f"Pool{K}ExtLo", 100 * ps14.loc[q, "lo"], "{:.1f}")
    mac(f"Pool{K}ExtHi", 100 * ps14.loc[q, "hi"], "{:.1f}")
    mac(f"Pool{K}ExtK", int(ps14.loc[q, "k_studies"]), "{:d}")
    mac(f"Pool{K}ExtN", int(ps14.loc[q, "n_total"]), "{:,d}")

(OUT / "numbers.tex").write_text("% auto-generated by experiments/report.py -- do not edit\n" +
                                 "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MACROS.items()) + "\n")
print(f"wrote {len(list(OUT.glob('*.tex')))} tex files, {len(list(OUT.glob('*.pdf')))} figures, {len(MACROS)} macros")
