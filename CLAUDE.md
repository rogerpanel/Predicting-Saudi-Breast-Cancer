# CLAUDE.md — working rules for this repository

Read `RUNBOOK_v0.2.md` for the step list and status. These rules apply to every change.

1. **No number is typed by hand into the paper.** Every figure, table and in-text number comes
   from `results/` → `experiments/report.py` → `paper/generated/` (`numbers.tex` macros,
   `tab_*.tex`, `fig_*.pdf`). After changing an analysis, re-run
   `make experiments report paper` and read the diff of `numbers.tex`.
2. **Every learned step stays inside the sklearn/imblearn Pipeline** (array copy → imputation →
   scaling → optional SMOTE → model). Never fit an imputer, scaler, resampler or feature selector
   on data that includes a test fold. `tests/test_pipeline.py` guards this; add a test with each
   new step.
3. **Leakage columns are never predictors** of grade: NPI, Nottingham component scores, stage,
   PAM50/IntClust/Oncotype (except in a labelled sensitivity analysis). **New: survival outcomes
   (S11–S12) are never predictors of grade.** Keep
   `test_leakage_columns_never_in_feature_sets` passing.
4. **In-situ disease is excluded, never relabelled.** ILC is never merged with IDC. Grade is
   invasive Nottingham grade 1–3 only.
5. **One row per patient.** Multi-sample or image sources use patient-grouped CV.
6. **Data are not redistributed.** `data/` is git-ignored; download scripts + `MANIFEST.json`
   are the provenance record. Respect CC BY-NC (Duke MRI). No source needing a signed DUA without
   the PI's written decision.
7. **Seed** = `configs/experiment.yaml: seed` (20261017). Never change it to improve a result.
8. Commit messages: imperative, one logical change, step id first; never commit `data/` or large
   `results/*.npz`.
9. **New: report honestly.** If an upgrade (S7–S14) weakens a claim, change the claim; do not drop
   the analysis.
10. **New: AI-use transparency.** Keep the AI-use declaration and the Methods sentence (S1)
    accurate if the workflow changes.
