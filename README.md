# Predicting-Saudi-Breast-Cancer

[![ci](https://github.com/rogerpanel/Predicting-Saudi-Breast-Cancer/actions/workflows/ci.yml/badge.svg)](https://github.com/rogerpanel/Predicting-Saudi-Breast-Cancer/actions/workflows/ci.yml)

**Predicting breast cancer histological grade from routine clinical data: multi-cohort external validation, leakage audit and transport to Saudi case-mix**: reproducibility package
(code, configuration, result files and manuscript sources).

Anyone can re-run everything from public data: **no ethics approval, data-use agreement or account is
needed**. Every table, figure and in-text number in the manuscript is generated from `results/` by
`experiments/report.py`.

## Quick start

```bash
git clone https://github.com/rogerpanel/Predicting-Saudi-Breast-Cancer && cd Predicting-Saudi-Breast-Cancer
python3 -m venv .venv && . .venv/bin/activate                 # Python 3.11+ (paper run: 3.13)
pip install -r requirements.txt
make data test          # download the open data (~10 MB), verify SHA-256 checksums, run the guard tests
make experiments        # E1–E14 (about 1–2 h on 4 CPU cores at the paper settings)
make report paper       # regenerate tables, figures, numbers.tex and the PDF (needs TeX Live + latexmk)
```

`make all` runs the whole chain. For a 15-minute check, set `cv.repeats: 2`, `bootstrap: 200`,
`mi.m: 2`, `transport_boot: 20`, `transport_psa: 50`, `utility.reps: 10` and `radiomics.repeats: 2` in `configs/experiment.yaml`
(numbers will differ slightly from the paper; the seed is fixed, so the paper settings reproduce
`paper/generated/numbers.tex` exactly).

Re-run a single stage, e.g. the leakage audit: `python experiments/run.py e4 && python experiments/report.py`.

## Data (downloaded, never redistributed)

| Cohort | Source | Country | Role | Graded n |
|---|---|---|---|---|
| METABRIC | cBioPortal `brca_metabric` | UK / Canada | development | 2386 |
| MSK-2018 | cBioPortal `breast_msk_2018` | USA | external (full features) | 1573 |
| Duke-Breast-Cancer-MRI | TCIA clinical + imaging-feature XLSX (checksummed GitHub mirror) | USA | external (full) + radiomics | 637 |
| MBCproject | cBioPortal `brca_mbcproject_2022` | USA / Canada | external (core) | 207 |
| Sanger | cBioPortal `brca_sanger` | UK / Europe | external (core) + leakage demo | 100 |
| Broad | cBioPortal `brca_broad` | Mexico, Vietnam | external (core) | 59 |
| BCCRC | cBioPortal `brca_bccrc` | Canada (TNBC) | descriptive | 63 |
| TCGA-BRCA | cBioPortal PanCancer Atlas | USA | descriptive (no grade) | – |
| Ljubljana | UCI id 14 (GitHub mirror) | Slovenia | sensitivity | 286 |

`scripts/download_tabular.py` fetches the files and checks them against `data/raw/MANIFEST.json`
(it warns if a custodian has updated a file). Duke data are CC BY-NC 4.0 (non-commercial use).
Saudi context enters only through published aggregate figures, transcribed with table and page
references in `configs/anchors.yaml`; `scripts/diff_anchors.py` supports a blind second transcription.

## What the experiments do

| Stage | Question | Key output |
|---|---|---|
| E1 | Cohort profiles; Kendall τb / Cramér's V / Spearman ρ with bootstrap CIs and BH-FDR | `tab_cohorts`, `tab_associations` |
| E2 | Nested 10×5 CV model ladder in METABRIC (baseline → LR → ordinal LR → kNN → RF → XGBoost → LightGBM); paired Δ vs LR | `tab_internal` |
| E2mi | Multiple imputation (m = 20, pooled predictions) and complete-case sensitivity | `tab_mi` |
| E3 | Frozen external validation (MSK-2018, Duke full; + MBCproject, Sanger, Broad core); leave-one-dataset-out | `tab_external`, `tab_lodo` |
| E4 | Leakage audit: NPI, SMOTE/imputation before split, grade components, record-level split | `tab_leakage` |
| E5 | Calibration, intercept update, per-grade O/E, decision curves | `tab_calibration`, `tab_oe` |
| E6 | SHAP direction tests vs pre-specified expectations; ordinal odds ratios | `tab_shap` |
| E7 | Raking to published Saudi case-mix (two anchors, bootstrap CIs, pooled anchor, age sensitivity) | `tab_transport`, `tab_agesens` |
| E8 | Ljubljana sensitivity | `tab_ljubljana` |
| E9 | Duke: clinical vs DCE-MRI radiomics vs fusion (nested CV) | `tab_duke_radiomics` |
| E7s | Transport sensitivity: published margins drawn from their sampling distributions, joint (subtype) raking, further Saudi and Gulf series | `tab_psa` |
| E10 | Riley/Pate multinomial sample size | `tab_samplesize` |
| E11 | Fitted LR and proportional-odds coefficients on the original scale; worked example | `tab_coefficients_*`, `results/e11_lr_coefficients.csv` |
| E12 | Utility: masked-grade simulation in METABRIC, Cox model of breast-cancer-specific survival, six ways of handling a missing grade | `tab_imputation` |
| E13 | Exploratory: grade 2 split by predicted P(grade 3), survival | `tab_grade2` |
| E14 | Pooled development with cohort intercepts; internal–external cross-validation; pooled sample size | `tab_iecv` |

E2 summaries use one estimator throughout: the mean over repeats of the per-repeat metric, with a
patient-level bootstrap applied within every repeat for the CI and for the paired difference from LR.
E3 adds a random-effects meta-analysis with prediction intervals (`tab_meta`).

## Use the published model

`results/e11_lr_coefficients.csv` holds the fitted multinomial model. Two calculators read it:

```bash
python tools/calculator.py --age 45 --postmeno 0 --er 0 --pr 0 --her2 1 --histo idc --t-cat 2 --n-pos 1 --local-g3 0.367
```

and `tools/grade_calculator.html` (a single offline page, generated by `experiments/report.py`).
`--local-g3` (or a full local grade distribution) applies the intercept update for a new setting.
The model is a research tool; it does not replace histological grading.

Figures are native pgfplots (`paper/figures/*_pgf.tex`) reading `paper/generated/data/*.csv`;
Figure 1 (study framework) is TikZ.

## Optional: TabPFN (tabular foundation model)

The pre-specified TabPFN rung needs gated weights from Hugging Face:
1. accept the model licence at https://huggingface.co/Prior-Labs (logged in);
2. create a read token and `export HF_TOKEN=hf_...`;
3. `make tabpfn` — adds TabPFN to E2/E3/E5/E7 without re-running the rest, then rebuilds the paper
   (the Methods/Limitations text updates automatically).

## Safeguards (`tests/`)
In-situ disease is excluded, never relabelled; ILC is never merged with IDC; one row per patient;
imputation, scaling and resampling are fitted inside training folds only; grade-encoding columns (NPI,
Nottingham component scores), stage and survival outcomes are never predictors of grade; the published
coefficients reproduce the fitted pipeline; multiple-imputation predictions are pooled over
distinct imputations.

## Layout
```
configs/      datasets.yaml · experiment.yaml (pre-specified plan, seed) · anchors.yaml (Saudi published figures)
scripts/      download_tabular.py · download_imaging.py (image-level arm, not run) · flatten_tex.py ·
              check_refs.py (Crossref check) · diff_anchors.py · wordcount.py
src/bcgrade/  harmonise.py · describe.py · models.py · evaluate.py · survival.py · utility.py
experiments/  run.py (E1–E14) · report.py (tables/figures/macros)
tools/        calculator.py · grade_calculator.html (generated)
tests/        pytest guards
results/      CSV/JSON results of the paper run (large .npz prediction files are regenerated, not stored)
paper/        main.tex · manuscript_anonymised.tex · title_page.tex · highlights.tex · graphical_abstract.tex ·
              sections/ · figures/ · generated/ · refs.bib
docs/         citation reports · cover letter draft · blind-transcription template
RUNBOOK_v0.2.md  step list and status
```

## Licence and citation
Code: MIT (`LICENSE`). Data remain under their custodians' terms. Citation details in `CITATION.cff`
(authors and DOI are completed at release).

## AI assistance
The analysis code was written with the assistance of a generative AI coding tool (Claude Code, Anthropic)
under the authors' direction; the authors reviewed it and are responsible for it. The same declaration
appears in the manuscript.
