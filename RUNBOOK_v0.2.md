# RUNBOOK v0.2: from v1 manuscript to submission (The Breast, then BCR)

Repository: `rogerpanel/Predicting-Saudi-Breast-Cancer` (audited at commit `0de7117`, 4 Dec 2026).
Target journal: **The Breast** (Elsevier; original article ≤ 3,000 words, abstract ≤ 250 words,
3–5 highlights ≤ 85 characters, single-anonymised). Fallbacks: *Breast Cancer Research* (BMC),
then *International Journal of Medical Informatics*.

---

## 0. Kickoff prompt (paste into a fresh Claude Code session at the repo root)

```text
You are working in the reproducibility repository for an open-data breast cancer grade-prediction
paper. Read RUNBOOK_v0.2.md and CLAUDE.md fully before doing anything.

1. Create a branch: git checkout -b submission-v0.2
2. Work through the steps in RUNBOOK_v0.2.md in order, starting at S0. Do one step at a time.
   For each step: do the Action, touch only the listed files (plus new tests), run the Acceptance
   check, update the Status table at the top of RUNBOOK_v0.2.md, and commit with an imperative
   message naming the step id (e.g. "S3: report one Table 3 estimator").
3. Never type a result number into the paper by hand (CLAUDE.md rule 1). Never change the seed.
4. After any step that changes an analysis, run `make experiments report paper` (or the single
   stage named in the step, then `python experiments/report.py`) and show me the diff of
   paper/generated/numbers.tex.
5. Stop and ask me before: changing a pre-specified analysis choice, anything that needs a login
   or token (Hugging Face, Kaggle, Zenodo), deleting results, or pushing to main.
6. When a step's acceptance check fails, report the output and propose a fix; do not skip the step.
Start with S0 now.
```

---

## 1. Status table (update as you go)

| Id | Step | Type | Status |
|---|---|---|---|
| S0 | Environment, data, reproduce v1 exactly | setup | Done 2026-12-04: 12 v1 tests pass, checksums unchanged, v1 `run.py all` reproduced every result CSV and `numbers.tex` with no diff |
| S1 | Correct the AI-use declaration | must-fix | Done (declaration + Methods sentence); **PI must confirm the wording** |
| S2 | Retitle: "Saudi case-mix", not "Saudi patients" | must-fix | Done; title shortened on 2026-12-04 at the author's request to "Predicting breast cancer grade from routine clinical data: external validation and transport to Saudi case-mix" |
| S3 | One estimator in Table 3 | must-fix | Done: mean of per-repeat metric, within-repeat patient bootstrap; sign(Δ) = sign of AUC difference (asserted in `report.py`) |
| S4 | Publish the fitted LR model + calculator | must-fix | Done: coefficient tables S18–S20, `results/e11_lr_coefficients.csv`, `tools/calculator.py`, `tools/grade_calculator.html`; unit test passes |
| S5 | Honest wording for pre-specification | must-fix | Done |
| S6 | Minor consistency fixes (k-NN range, leakage table, wording) | must-fix | Done |
| S7 | Ordinal c-index (ORC) and multinomial calibration | upgrade | Done: ORC in Tables 2–3; multinomial recalibration (one slope per linear predictor) in Table S17, Figure S9 |
| S8 | Random-effects meta-analysis of external performance | upgrade | Done: Table S16, Figure S5 |
| S9 | Leakage audit with repeats and CIs | upgrade | Done: 10 repeats, bootstrap CIs; 8 of 8 intervals exclude zero |
| S10 | TabPFN (R5) | upgrade | **Not run: needs a Hugging Face token (stop rule).** One-line explanation kept in Limitations |
| S11 | Utility demo: masked-grade imputation in METABRIC (survival) | upgrade, high value | Done. **Finding weakens the imputation claim** (model-only MI attenuates the grade HR; outcome-based MI and complete case are near unbiased); abstract, Results and Discussion changed accordingly |
| S12 | Grade-2 re-stratification and survival | upgrade | Done (exploratory): split separates survival unadjusted, not after full adjustment |
| S13 | Pooled development with internal–external CV | upgrade | Done: pooling gave no gain; pooled sample size still not met (5,978 needed vs 4,596) |
| S14 | Transport: joint raking, anchor uncertainty, Gulf anchors (R6) | upgrade | Done as labelled sensitivity analyses (primary raking unchanged): 5 further Saudi/Gulf series, subtype raking, 1,000-draw PSA. New values await V2 (S19) |
| S15 | Related-work and novelty claim | must-fix | Done; all new references verified against Crossref |
| S16 | Imaging arms R8–R9: decide scope | decision | Recommended default applied (imaging-arm sentence and references removed); **awaiting PI decision** |
| S17 | Restructure to The Breast format (3,000 words) | submission | Done: main text 2,986 words, abstract 250, 6 display items; every supplementary item cited from the main text |
| S18 | V1 automated DOI check | verification | Done: 0 mismatches, 0 uncited (`docs/citation_report_v2.md`) |
| S19 | V2 blind second transcription of Saudi anchors | verification | Template ready (`docs/anchors_blind_template.yaml`, `scripts/diff_anchors.py`); **human step pending** |
| S20 | V3 STROBE checklist + TRIPOD+AI pointers fixed | verification | Done: STROBE (Table S27) and TRIPOD+AI (Table S26) compile with valid pointers; **official TRIPOD+AI item wording not checked against the published checklist (offline)** |
| S21 | V4 clean-machine re-run + GitHub Action | verification | Done 2026-12-04: fresh clone, `run.py all` + `report.py`; result files and `numbers.tex` identical to the committed ones (three stale files from before the estimator and recalibration changes were replaced by the clean-run output: `e2mi.csv`, `e9_duke_radiomics.csv`, `e14_iecv.csv`). CI workflow added; its first run happens on GitHub |
| S22 | G1 Zenodo release, CITATION.cff, repo name | release | Repo name, README, CITATION.cff (v1.1.0) fixed. **Zenodo DOI and tag need the PI's login (stop rule)**; `cffconvert --validate` not run; `LICENSE` file is empty |
| S23 | Final submission package | submission | Retargeted on 2026-12-05 to *Breast Cancer Research and Treatment* (Springer) at the author's decision, because The Breast has no fee-free route. `make paper docx submission` builds `dist/submission/`: LaTeX archive (single file + figures), separate Supplementary Information, cover letter. Journal instructions could not be read automatically; **author to check them before upload** |

**Human actions outstanding (2026-12-04).** (1) PI confirms the AI-use wording (S1) and the choice to
drop the imaging arms (S16). (2) Hugging Face token if TabPFN is wanted (S10). (3) A second person
fills `docs/anchors_blind_template.yaml` from the source papers; then run
`python scripts/diff_anchors.py docs/anchors_blind_<initials>.yaml` (S19). (4) Zenodo–GitHub link, tag
`v1.1.0`, DOI into `CITATION.cff` and `declarations.tex` (S22). (5) Put licence text and copyright holder
in the empty `LICENSE` file. (6) Check the TCIA dataset citation (`saha2021dukedata`, not in Crossref),
the two literature figures quoted in the Discussion (AUC 0.835, Kim 2025; 198 patients and AUC 0.795,
Wang 2026) and the TRIPOD+AI item wording against the sources. (7) Confirm that the anonymous mirror
link in `main.tex` exists before a double-anonymised submission. (8) Authors, funding, competing
interests, cover letter (S23). The S11–S14 analyses were added after the main experiments and were not
registered on OSF beforehand; the manuscript says so.

Already done in v1 (do not redo): R3 (10×5 CV, 2,000 bootstraps), R4 (MI m=20), R7 (sample size,
criteria **not met**: 4,477 needed vs 2,386), R10 (Duke clinical + radiomics), R11 (no hand-typed
numbers in `paper/sections`).

---

## 2. Steps

### S0 — Environment, data, reproduce v1
**Action.** `python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt`;
`make data test`; `make experiments report paper`.
**Files.** none (read-only check).
**Accept.** 12 tests pass; `git diff data/raw/MANIFEST.json` empty (if not, record the custodian
update date in `paper/sections/declarations.tex`); `git diff paper/generated/numbers.tex` shows no
change beyond ±0.002. If numbers move, compare package versions with
`results/run_e1_e2_e3_e4_e5_e6_e7_e8_e2mi_e9_e10.json` before going on.

### S1 — Correct the AI-use declaration
**Why.** The submitted PDF says no language model was used "except for results verification".
That is inaccurate: Claude / Claude Code wrote analysis code, checked references and drafted
text. The repo's `declarations.tex` already says this correctly, with a "[Confirm or edit…]"
placeholder. Elsevier's declaration covers only writing; use of AI in the research itself must be
described in Methods.
**Action.**
1. In `paper/sections/declarations.tex`, replace the AI paragraph with an accurate statement
   (draft, PI to confirm):
   "During the preparation of this work the authors used Claude (Anthropic) via Claude Code to
   write and test analysis code, to check references and to draft and edit text. The authors
   specified the analysis plan, reviewed all code and output, verified the results against the
   generated result files, and take full responsibility for the content of the publication."
   Remove the bracketed placeholder.
2. In `paper/sections/methods.tex` (Software and reproducibility), add one sentence: analysis code
   was written with AI assistance (Claude Code), reviewed by the authors, and is guarded by unit
   tests that enforce the harmonisation and leakage rules.
3. Make sure no other copy (Word/Overleaf) carries the old wording.
**Accept.** `grep -n "did not used" -r paper/` returns nothing; PI has signed off the wording.

### S2 — Retitle
**Action.** Change the title in `paper/main.tex`, `paper/manuscript_anonymised.tex`,
`README.md`, `CITATION.cff` to:
"Predicting breast cancer histological grade from routine clinical data: multi-cohort external
validation, leakage audit and transport to Saudi case-mix".
Also search sections for "Saudi patients" and change claims that imply patient-level Saudi data
to "patients with a Saudi case-mix" / "published Saudi series".
**Accept.** `grep -rn "transport to Saudi patients" .` returns nothing.

### S3 — One estimator in Table 3
**Why.** Table 3 shows `macro_auc` (mean of per-repeat AUCs) but Δ vs LR uses
`macro_auc_avgoof` (AUC of predictions averaged across repeats). XGBoost reads 0.723 vs LR 0.725
yet Δ = +0.001. Averaging OOF predictions over repeats is also a bagging step that helps
high-variance models (k-NN 0.715→0.717, LightGBM 0.719→0.723, LR unchanged).
**Action.**
1. In `experiments/run.py::e2/add_delta`, compute the primary paired Δ **per repeat** (Δ of
   per-repeat AUCs, same outer folds) and report its mean with a CI from the patient-level
   bootstrap applied within each repeat (or Nadeau–Bengio corrected repeated-CV variance).
   Keep the averaged-prediction version as a sensitivity column.
2. In `experiments/report.py` (Table 3 block, `dcell`), show point estimate and Δ from the same
   estimator; add a footnote naming it.
3. Update the Methods sentence on paired comparison and the Results sentence "no model exceeded LR
   by more than…" (macros regenerate).
**Files.** `experiments/run.py`, `experiments/report.py`, `paper/sections/methods.tex`,
`paper/sections/results.tex`.
**Accept.** For every row, sign(Δ) agrees with sign(AUC_model − AUC_LR) shown in the table;
conclusion (no learner beats LR) unchanged or rewritten if it changes.

### S4 — Publish the fitted model
**Why.** TRIPOD+AI item 22 says "fitted coefficients in the repository"; no such file exists. The
paper's message is that LR is enough, so the equation must be usable.
**Action.**
1. New stage `e11` in `experiments/run.py`: fit the multinomial LR (full set; and core set) on
   all METABRIC with the tuned penalty and the in-pipeline imputation; save
   `results/e11_lr_coefficients.csv` (class, term, coefficient on the original scale — undo the
   standardisation — and bootstrap 95% CI, 2,000 resamples), plus intercepts and the training
   prevalence.
2. Same for the proportional-odds model (cut-points + coefficients).
3. `experiments/report.py`: `tab_coefficients.tex` (main text or Supplement) and a worked example
   row (e.g. 45-year-old, ER−, PR−, HER2+, IDC, T2, N+ → P(G1/G2/G3)).
4. `tools/grade_calculator.xlsx` (or `tools/calculator.py` + a single-file HTML) that takes the
   eight predictors and a **local grade-3 prevalence** and returns intercept-updated probabilities
   (shift the G3 logit by logit(local prev) − logit(METABRIC prev) as a documented approximation,
   or re-solve all intercepts to match a local 3-class distribution).
5. Point TRIPOD+AI item 22 in `paper/sections/tripod.tex` to the table and the calculator.
**Accept.** Unit test: probabilities computed from the CSV coefficients equal
`pipeline.predict_proba` to 1e-6 on 20 random METABRIC rows (complete cases).

### S5 — Honest pre-specification wording
**Why.** The paper says the plan was fixed "before running any experiment". The public Git history
starts on 1 Nov 2026 with code, config and results in one push, so this cannot be shown.
**Action.** In `paper/sections/methods.tex` change to: "Before the main experiments we fixed the
feature sets, models, metrics, expected directions of effect and re-weighting targets in a
configuration file (`configs/experiment.yaml`); the study was not prospectively registered."
If any earlier private history/timestamps exist (local git, email, OSF), cite them instead. For
future work, register the S11–S14 extension plan on OSF before running it and cite the timestamp.
**Accept.** No sentence claims verifiable pre-registration that the repo cannot show.

### S6 — Minor consistency fixes
**Action.**
1. External ranges (`report.py` macros `CoreMskMin/Max`, `FullMskMin/Max`, `CoreExtAucMax`,
   etc.) include k-NN, which Table 4 omits. Either add k-NN rows to `tab_external.tex` or exclude
   k-NN from the macros — pick one and make text, table and Figure 4 agree.
2. Leakage table: state in the caption and Methods that the honest SMOTE arm uses **in-fold**
   SMOTE with fixed hyper-parameters (k=5; depth 4), which is why its AUC differs from Table 3; and
   that the leaky SMOTE arm evaluates on synthetic, rebalanced folds.
3. Record-level split: state that the extra MSK records are duplicates of each patient's
   harmonised row (`n_samples`), i.e. a simulation of multi-sample leakage. Text says
   "1-nearest neighbour"; table says "k-NN" — use "1-NN".
4. Results text "AUC 0.752 for Ordinal LR (prop. odds)" — rewrite the macro sentence naturally and
   check which model is highest (XGBoost 0.753).
5. Abstract/Discussion "raised each cohort's grade-3 share by +9.6 to +10.3 points" — say
   "under the Dammam profile"; give the Riyadh range (+3.4 to +8.7) too.
6. The Saudi-weighted AUC rise (0.727→0.790) reflects a wider case-mix spread, not better
   performance: say so or move to Supplement.
7. Add an explicit "Patient and public involvement: none" statement (TRIPOD+AI item 19).
8. Duke data: cite the TCIA collection DOI/version as the source, and name the mirror only as the
   retrieval route; confirm CC BY-NC permits it.
**Files.** `experiments/report.py`, `paper/sections/*.tex`.
**Accept.** Every range in the text can be recomputed from the table it cites.

### S7 — Ordinal c-index and multinomial calibration
**Action.** In `src/bcgrade/evaluate.py` add `orc(y, P)` (ordinal c-statistic, Van Calster et al.
2020: mean pairwise AUC over ordered category pairs using the expected grade or the cumulative
probabilities) and multinomial calibration (Van Hoorde et al. 2014: multinomial recalibration
intercepts/slopes; vector-spline or per-class LOWESS plots). Add both to E2, E3 and E5 outputs.
Report ORC as a co-primary discrimination measure; add a supplementary calibration figure for all
three grades.
**Accept.** Tests: ORC = 0.5 for constant predictions and = 1 for perfect ordering;
recalibration of perfectly calibrated simulated data returns intercepts ≈ 0, slopes ≈ 1.

### S8 — Meta-analysis of external performance
**Action.** New function in `evaluate.py` + stage in E3: random-effects (REML or DL) pooling of
logit(AUC) and the grade-3 calibration intercept across the five external cohorts (full and core
sets separately), with 95% CI and 95% **prediction interval** (Riley/Debray). Forest plot
`fig_external_forest`.
**Accept.** Pooled estimates and PIs appear in Results via macros; the Discussion sentence
"discrimination transported well" is backed by the PI.

### S9 — Leakage audit with uncertainty
**Action.** In `run.py::e4`, use 10×5 repeated CV for every honest/leaky pair and bootstrap the
inflation (paired, 2,000 resamples). Report inflation with 95% CI in `tab_leakage.tex`.
**Accept.** Every inflation has a CI; headline "+0.297" is regenerated from the macro.

### S10 — TabPFN (R5)
**Action.** PI accepts the licence at Hugging Face (Prior-Labs) and gives a read token;
`export HF_TOKEN=...`; `make tabpfn`. If the model weights still cannot be retrieved, keep the
"not run" statement but explain it in one line.
**Accept.** `results/optional_models_status.json` says "ran", or the paper explains why not.

### S11 — Utility demonstration: grade imputation in METABRIC (highest-value upgrade)
**Why.** Reviewers will ask what a 0.72-AUC grade model is for. Registry imputation is the claimed
use; show it.
**Action.**
1. `harmonise.py::metabric`: keep survival columns from the cBioPortal patient file
   (check names: `OS_MONTHS`, `OS_STATUS`, `RFS_MONTHS`, `RFS_STATUS`, `VITAL_STATUS` — the last
   distinguishes death from disease). Add breast-cancer-specific survival (BCSS) as the primary
   endpoint. Do not use survival as a predictor anywhere.
2. New stage `e12`: within METABRIC, run a masking simulation (200 repetitions): mask grade
   completely at random in 20%, 40%, 60% of patients, and also missing-not-at-random (more masking
   in older / ER+ patients). Compare, for a Cox model of BCSS with age, size, nodes, ER, HER2 and
   grade:
   (a) full-data truth; (b) complete-case; (c) "assume grade 2"; (d) single imputation from the LR
   model; (e) multiple imputation (m=20) drawing grade from the predicted probabilities, pooled by
   Rubin's rules; (f) MICE with grade imputed using outcome (event indicator + Nelson–Aalen), the
   standard best practice.
   Metrics: bias and coverage of the grade hazard ratios, and of the NPI-based risk groups;
   C-index of the Cox model.
3. Optional: compute NPI with imputed grade and compare NPI group assignment with the true one
   (agreement, weighted κ).
4. Table `tab_imputation.tex`, figure `fig_imputation`; new Results subsection (short) and one
   Discussion paragraph.
**Accept.** Results reported for every scenario with Monte-Carlo SE; text states honestly whether
model-based imputation beats the simple alternatives (if MICE-with-outcome wins, say so — the
model's value is then as the imputation model's grade component).

### S12 — Grade-2 re-stratification
**Action.** In METABRIC grade-2 patients, split by predicted P(grade 3) (pre-specify cut: above vs
below the METABRIC grade-3 prevalence, plus tertiles as sensitivity). Kaplan–Meier and Cox HR for
BCSS adjusted for NPI components excluding grade. Compare with Sotiriou 2006 genomic grade.
**Accept.** HR with 95% CI reported; stated as exploratory.

### S13 — Pooled development with internal–external CV
**Why.** Sample-size criteria are not met for METABRIC alone (4,477 vs 2,386).
**Action.** New design in E3: develop on METABRIC + MSK-2018 + Duke (full set; 4,596 patients)
with cohort as a random/fixed intercept or with cohort-specific intercepts, and internal–external
cross-validation (leave one cohort out). Recompute the Riley/Pate sample size for the pooled set
(`e10`).
**Accept.** Pooled model's held-out calibration intercepts and AUCs reported against the
METABRIC-only model; sample-size criteria status updated in text.

### S14 — Stronger transport (R6 completion)
**Action.**
1. Search for further Saudi and Gulf series (UAE, Kuwait, Oman, Qatar, Bahrain) reporting grade +
   ER/PR/HER2 + histology + age; transcribe to `configs/anchors.yaml` with table/page refs.
2. Joint raking: where any series reports ER×HER2 or subtype counts (HR+/HER2−, HER2+, TNBC), rake
   on subtype instead of separate ER/PR/HER2 margins.
3. Probabilistic sensitivity: draw anchor margins from Beta distributions using the published
   counts (and the age share from Uniform(0.40, 0.60) when unreported), re-rake 1,000 times,
   report the distribution of re-weighted and predicted grade-3 shares.
4. Discussion: list concrete explanations for the paradox (grading practice, ER/HER2 assay and
   cut-off differences across eras, referral/stage mix — Riyadh is 39.8% stage IV) and say which
   the data can and cannot address.
**Accept.** Every new anchor value has a citation + page/table in a YAML comment and enters V2.

### S15 — Related work and the novelty claim
**Action.** In `introduction.tex` and `discussion.tex`, cite and position against:
routine-variable Oncotype RS nomograms (Orucevic et al., BCRT 2017;163:51–61; Japanese RS
nomogram, Breast Cancer 2024;31:1018–27), Magee equations, Kim et al. BCR 2025;27:58 (UNI, AUC
0.835 — note 10.1186/s13058-025-02047-0 is the correction notice, use the article DOI), the BCR
2024 NHG-like deep-learning grader, and the 2026 Frontiers in Oncology DCE-MRI radiomics study
(198 patients, LR AUC 0.795, no clinical baseline). Soften "We found no study…" to a scoped claim.
**Accept.** Each new reference verified in S18.

### S16 — Imaging arms R8–R9 (PI decision)
**Recommendation.** Drop KAU-BCMD / CDD-CESM / BUSI from this paper: they predict BI-RADS or
benign/malignant, not grade, and would dilute a 3,000-word article. Keep the scripts for a
separate imaging paper. If the PI wants them anyway, follow v0.1 R8–R9 unchanged on a GPU machine.
**Action.** Ask the PI; then either remove the Limitations sentence about them or run R8–R9.
**Accept.** Decision recorded in this table.

### S17 — Restructure for The Breast
**Action.**
1. Main text ≤ 3,000 words (now ≈ 6,000): keep Introduction (≈ 400), Methods (≈ 1,000),
   Results (≈ 900), Discussion (≈ 700). Move to Supplement: full association table (Table 2),
   Figure 3, Table 5, Ljubljana, LODO, MI, per-grade calibration, age sensitivity, the detailed
   transport table (keep one transport figure), radiomics table (keep one sentence + figure in
   Supplement).
2. Main display items (≤ 6): Fig 1 framework, Table 1 cohorts, Table 3 ladder, Table 4 external
   (LR + XGBoost + baseline only; full table to Supplement), Fig 5 calibration/DCA, Fig 9
   transport (+ utility result from S11 if done).
3. Abstract ≤ 250 words, structured. Highlights: 3–5 bullets ≤ 85 characters (`highlights.tex`
   already exists; update for S2/S11).
4. Build: `make paper`; `texcount` on `manuscript_anonymised.tex` main body.
**Accept.** `texcount -inc -sum` main text ≤ 3,000; abstract ≤ 250; every moved item is cited
from the main text as Supplementary Table/Figure Sx.

### S18 — V1 automated DOI check
**Action.** Script `scripts/check_refs.py`: for every `refs.bib` entry with a DOI, query Crossref
(`https://api.crossref.org/works/<doi>`) and compare title, first author, year, journal; flag
mismatches. Fix: Bussola LNCS volume/DOI; rename `wang2022duke` to `wang2022bctt` unless its full
text confirms Duke data; remove uncited entries.
**Accept.** Script output: 0 mismatches; report saved to `docs/citation_report_v2.md`.

### S19 — V2 blind anchor check (human)
**Action.** A second person re-transcribes `configs/anchors.yaml` values from the source PDFs
without seeing the file; Claude Code diffs the two and lists discrepancies.
**Accept.** Zero unresolved differences; reader's initials + date in a YAML comment.

### S20 — V3 checklists
**Action.** Complete the STROBE checklist (`paper/sections/strobe.tex`, supplement) and re-point
TRIPOD+AI items 19 (PPI statement from S6) and 22 (coefficients from S4). Use the official
TRIPOD+AI checklist wording.
**Accept.** Every checklist location exists in the compiled PDF.

### S21 — V4 clean re-run + CI
**Action.** On a clean machine or container: `git clone … && make all`; compare
`paper/generated/numbers.tex` with the committed one. Add `.github/workflows/ci.yml` running
`make data test` on push (Python 3.13, CPU, < 5 min).
**Accept.** `git diff --stat paper/generated/numbers.tex` empty; CI badge green in README.

### S22 — G1 release
**Action.** Fix the repo name in README/CITATION.cff (`bc-grade-opendata` →
`Predicting-Saudi-Breast-Cancer`, or rename the repo); enable Zenodo–GitHub; tag `v1.1.0`; put
the DOI in `CITATION.cff` and `declarations.tex`. Keep the anonymous.4open.science link for any
double-anonymised venue.
**Accept.** DOI resolves; `CITATION.cff` validates (`cffconvert --validate`).

### S23 — Submission package
**Action.** `make overleaf review`; check: title page (separate), anonymised manuscript,
highlights, graphical abstract, supplement, TRIPOD+AI + STROBE PDFs, cover letter (state open
data, reproducibility, leakage audit, Saudi relevance, AI-use disclosure).
**Accept.** PI sign-off.

---

## 3. CLAUDE.md — working rules (unchanged from v0.1, plus two)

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
