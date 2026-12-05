# Cover letter

> No result number is typed here by hand: quote numbers from the compiled manuscript only.

5 December 2026

The Editor-in-Chief  
*The Breast*

Dear Editor,

I submit the original article **"Predicting breast cancer grade from routine clinical data: external validation and transport to Saudi case-mix"** for
consideration in *The Breast*.

**What the paper does.** Histological grade is central to breast cancer care, yet it is often
missing from registry and trial records and is only moderately reproducible. I asked how much of
grade can be recovered from the variables that every record already holds (age, menopausal status,
ER, PR, HER2, histological type, tumour size and nodal status), using only open, patient-level data
from several countries, and what such a model would predict under the case-mix of Saudi patients.

**Why it should interest your readers.**

1. *External validation and calibration, not only discrimination.* Models developed in METABRIC were
   frozen and tested in five external cohorts. The paper reports calibration for all three grades, a
   random-effects summary with prediction intervals, and a simple intercept update.
2. *A simple model is enough.* Logistic regression was not beaten by any flexible learner. The full
   model (coefficients, intercepts, a worked example and a calculator) is published, so others can
   use and test it.
3. *A leakage audit.* The paper measures, with confidence intervals, how much common shortcuts in public
   breast cancer data (grade-containing variables, preprocessing before data splitting,
   record-level splitting) inflate apparent performance.
4. *A tested use.* In a masking study with breast-cancer-specific survival the paper compares ways of
   handling a missing grade, and reports honestly where the prediction model helps and where a
   standard imputation model that includes the outcome is better.
5. *Relevance to Saudi Arabia and the Gulf.* The open cohorts are re-weighted to published Saudi and
   Gulf case-mix, with a probabilistic sensitivity analysis of the published figures, which shows why
   a model trained elsewhere needs local recalibration.

**Open data and reproducibility.** All data are public and are downloaded with recorded checksums;
none are redistributed. One command regenerates every table, figure and number in the paper. The
code, configuration, result files and unit tests are available at
<https://github.com/rogerpanel/Predicting-Saudi-Breast-Cancer>. Reporting follows TRIPOD+AI and STROBE; both checklists are in the Supplementary Material.

**Use of generative AI.** As declared in the manuscript, the analysis code was written, and the
manuscript text was drafted and edited, with the assistance of a generative AI tool (Claude Code,
Anthropic) under the author's direction. The author reviewed and verified the code, the results
and the text, and takes full responsibility for the content.

**Declarations.** The work is original, is not under consideration elsewhere, and the sole author has
approved the submission. No ethics approval was required (secondary analysis of de-identified
public data). Funding: this research did not receive any specific grant from funding agencies in the public,
commercial, or not-for-profit sectors. Competing interests: none.

Yours sincerely,

Dr. Aminat Abiola Ajibola  
Assistant Professor  
College of Computer Science and Engineering  
University of Hafr Al-Batin  
Eastern Province, Kingdom of Saudi Arabia  
Telephone: +966-550047554  
E-mail: a3ajibola@gmail.com  
ORCID: 0000-0003-3387-6845

---

## Submission package checklist (S23)

| Item | File | Status |
|---|---|---|
| Title page (separate) | `paper/title_page.pdf` | built |
| Manuscript (named) | `paper/main.pdf` | built |
| Manuscript (anonymised, line-numbered) | `paper/manuscript_anonymised.pdf` | built |
| Highlights | `paper/highlights.pdf` | built |
| Graphical abstract | `paper/graphical_abstract.pdf` | built |
| Supplementary Material (methods, results, tables, figures, TRIPOD+AI, STROBE) | final pages of the manuscript PDF | built; split into a separate file at upload if the system asks |
| Cover letter | `docs/submission/cover_letter.docx` (built from this file by `make docx`) | built |
| Title page (Word) | `docs/submission/title_page.docx` | built |
| Overleaf / reviewer archives | `make overleaf review` → `dist/` | built on demand |

## Items that need the author (not done by the AI assistant)

See the "Human actions" list at the end of `RUNBOOK_v0.2.md`.
