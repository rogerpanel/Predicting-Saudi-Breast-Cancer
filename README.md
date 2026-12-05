# Predicting breast cancer grade from routine clinical data

[![ci](https://github.com/rogerpanel/Predicting-Saudi-Breast-Cancer/actions/workflows/ci.yml/badge.svg)](https://github.com/rogerpanel/Predicting-Saudi-Breast-Cancer/actions/workflows/ci.yml)

Reproducibility package for the manuscript **"Predicting breast cancer grade from routine clinical data: external validation and transport to Saudi case-mix"**.

The package holds the code, the analysis settings, the result files and the manuscript sources. All
data are public and are downloaded by a script; no data are stored here. Every table, figure and
number in the manuscript is produced from the result files by code, so anyone can check them.

## 1. What the study asks

1. How well do eight routine variables (age, menopausal status, ER, PR, HER2, histological type,
   T category, nodal status) predict Nottingham grade 1, 2 or 3?
2. Does a model developed in one cohort work unchanged in other cohorts, and is it calibrated there?
3. How much do common data-leakage shortcuts inflate apparent performance?
4. Is the model useful for filling in a missing grade in a survival analysis?
5. What does the model predict under the case-mix of published Saudi and Gulf series?

## 2. For reviewers: a 10-minute check

No account, ethics approval or data-use agreement is needed.

```bash
python3 -m venv .venv && . .venv/bin/activate      # Python 3.11 or later (paper run: 3.13)
pip install -r requirements.txt
make data test                                     # download ~10 MB of open data, verify checksums, run the guard tests
cp paper/generated/numbers.tex /tmp/numbers_before.tex
python experiments/report.py                       # rebuild every table, figure and number from results/
diff /tmp/numbers_before.tex paper/generated/numbers.tex && echo "numbers reproduced"
```

`results/` already contains the result files of the paper run, so these commands confirm that the
numbers in the manuscript come from them. To use the published model directly:

```bash
python tools/calculator.py --age 45 --postmeno 0 --er 0 --pr 0 --her2 1 --histo idc --t-cat 2 --n-pos 1 --local-g3 0.367
```

or open `tools/grade_calculator.html` in a browser (works offline). The model is a research tool;
it does not replace histological grading.

## 3. Full reproduction

```bash
make all        # data -> tests -> experiments -> report -> paper
```

| Step | Command | Time on 4 CPU cores | Needs |
|---|---|---|---|
| Download and verify data | `make data` | 1 min | internet |
| Guard tests | `make test` | 10 s | – |
| All analyses (E1–E14) | `make experiments` | 1–2 h | – |
| Tables, figures, numbers | `make report` | 1 min | – |
| PDFs | `make paper` | 3 min | TeX Live, latexmk |

The random seed is fixed in `configs/experiment.yaml`, so the paper settings reproduce
`paper/generated/numbers.tex`. For a quick run (about 15 minutes; numbers differ slightly) set
`cv.repeats: 2`, `bootstrap: 200`, `mi.m: 2`, `transport_boot: 20`, `transport_psa: 50`,
`utility.reps: 10` and `radiomics.repeats: 2` in that file. One stage can be re-run alone, for
example `python experiments/run.py e4 && python experiments/report.py`.

## 4. Data

Data are downloaded from their custodians and are never redistributed. `data/raw/MANIFEST.json`
records the SHA-256 checksum of every file; `scripts/download_tabular.py` warns if a file has changed.

| Cohort | Source | Country | Role | Graded patients |
|---|---|---|---|---|
| METABRIC | cBioPortal `brca_metabric` | UK, Canada | development | 2,386 |
| MSK-2018 | cBioPortal `breast_msk_2018` | USA | external validation, all predictors | 1,573 |
| Duke-Breast-Cancer-MRI | The Cancer Imaging Archive (clinical and imaging-feature tables) | USA | external validation, all predictors; radiomics | 637 |
| MBCproject | cBioPortal `brca_mbcproject_2022` | USA, Canada | external validation, core predictors | 207 |
| Sanger | cBioPortal `brca_sanger` | UK, Europe | external validation, core predictors; leakage demonstration | 100 |
| Broad | cBioPortal `brca_broad` | Mexico, Vietnam | external validation, core predictors | 59 |
| BCCRC | cBioPortal `brca_bccrc` | Canada | description only (triple-negative) | 63 |
| TCGA-BRCA | cBioPortal PanCancer Atlas | USA | description only (no grade) | – |
| Ljubljana | UCI Machine Learning Repository | Slovenia | sensitivity analysis | 286 |

Duke data are licensed CC BY-NC 4.0 (non-commercial use). Saudi and Gulf information enters only as
published summary figures, transcribed with table references in `configs/anchors.yaml`.

## 5. Analyses and where their results appear

| Stage | Question | Output in `paper/generated/` |
|---|---|---|
| E1 | Cohort description; associations of each variable with grade | `tab_cohorts`, `tab_associations` |
| E2 | Seven models in METABRIC, nested 10×5-fold cross-validation, paired difference from logistic regression | `tab_internal` |
| E2mi | Multiple imputation and complete-case sensitivity | `tab_mi` |
| E3 | Frozen models in five external cohorts; leave-one-dataset-out; random-effects meta-analysis | `tab_external`, `tab_lodo`, `tab_meta` |
| E4 | Leakage audit with repeats and confidence intervals | `tab_leakage` |
| E5 | Calibration for all three grades, intercept update, decision curves | `tab_calibration`, `tab_oe`, `tab_mcal` |
| E6 | Direction of effects against pre-specified expectations | `tab_shap` |
| E7 | Re-weighting to published Saudi case-mix (primary analysis) | `tab_transport`, `tab_agesens` |
| E7s | Sensitivity: uncertainty of the published figures, joint receptor subtypes, further Saudi and Gulf series | `tab_psa` |
| E8 | Ljubljana sensitivity analysis | `tab_ljubljana` |
| E9 | Duke: clinical variables, MRI radiomics, both | `tab_duke_radiomics` |
| E10 | Minimum sample size | `tab_samplesize` |
| E11 | Fitted coefficients on the original scale; worked example | `tab_coefficients_*`, `results/e11_lr_coefficients.csv` |
| E12 | Masked-grade study: six ways to handle a missing grade in a survival model | `tab_imputation`, `tab_imputation_full` |
| E13 | Exploratory: grade 2 split by predicted probability of grade 3 | `tab_grade2` |
| E14 | Pooled development with internal–external cross-validation | `tab_iecv`, `tab_samplesize_pooled` |

## 6. Safeguards

`tests/test_pipeline.py` enforces the rules that protect the results:

- in-situ disease is excluded and never relabelled; lobular carcinoma is never merged with ductal;
- one row per patient;
- imputation, scaling and resampling are fitted inside training folds only;
- variables that contain grade (Nottingham Prognostic Index, Nottingham component scores), stage and
  survival outcomes are never predictors of grade;
- the published coefficients reproduce the fitted model's probabilities;
- series added in the transport sensitivity analysis never enter the primary analysis.

`scripts/check_refs.py` checks every reference with a DOI against Crossref
(`docs/citation_report_v2.md`). `scripts/diff_anchors.py` supports an independent second
transcription of the published Saudi and Gulf figures.

## 7. Layout

```
configs/      experiment.yaml (settings, seed) · datasets.yaml (sources) · anchors.yaml (published Saudi and Gulf figures)
scripts/      download_tabular.py · check_refs.py · diff_anchors.py · wordcount.py · flatten_tex.py
src/bcgrade/  harmonise.py · describe.py · models.py · evaluate.py · survival.py · utility.py
experiments/  run.py (stages E1–E14) · report.py (tables, figures, numbers)
tests/        guard tests
tools/        calculator.py · grade_calculator.html
results/      result files of the paper run (CSV and JSON)
paper/        main.tex · sections/ · figures/ · generated/ · refs.bib · compiled PDFs
docs/         reference-check reports · template for the second transcription
```

## 8. Manuscript

`make paper` builds the manuscript (`paper/main.pdf`) and the Supplementary Information
(`paper/supplementary.pdf`: methods, results, tables, figures, TRIPOD+AI and STROBE checklists).
`make submission` assembles the upload set in `dist/submission/`: one LaTeX archive (a single
`.tex` file with the figures), the supplementary PDF and the cover letter.
`make wordcount` reports the word counts. `make overleaf` writes `dist/overleaf.zip`, a
self-contained project for Overleaf (see `OVERLEAF_README.md` inside it). `make review` writes the
archive for reviewers.

Do not type result numbers into the text. They are macros defined in
`paper/generated/numbers.tex`, which `experiments/report.py` writes.

## 9. Known limits

- The planned TabPFN model was not run; its weights need a registered account (`make tabpfn`).
- Figures from the added Saudi and Gulf series were transcribed once and await a second, independent
  transcription.
- The analysis settings were fixed in `configs/experiment.yaml` before the main experiments, but the
  study was not registered. Stages E7s and E11–E14 were added afterwards.

## 10. Licence, citation and AI assistance

Code: MIT (`LICENSE`). Data remain under their custodians' terms. Please cite the manuscript and this
repository (`CITATION.cff`).

The analysis code was written with the assistance of a generative AI coding tool (Claude Code,
Anthropic) under the author's direction. The author reviewed it and is responsible for it. The same
declaration appears in the manuscript.
