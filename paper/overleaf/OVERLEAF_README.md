# Overleaf project: how to use and edit

## Upload
Overleaf → New Project → Upload Project → choose `overleaf.zip`. Compiler: **pdfLaTeX** (the default).
In Menu → Main document choose the file you want to build:

| Main document | Produces |
|---|---|
| `main.tex` | named manuscript with the Supplementary Material at the end |
| `manuscript_anonymised.tex` | the same without author details, with line numbers |
| `title_page.tex` | separate title page |
| `highlights.tex` | highlights (3–5 bullets, 85 characters each at most) |
| `graphical_abstract.tex` | graphical abstract |

The figures are drawn by LaTeX (pgfplots), so the first compile of `main.tex` takes one to two
minutes. If a free Overleaf plan times out, switch Menu → Compile mode to *Fast [draft]* while
editing, or compile on a computer with `latexmk -pdf main.tex`.

## What to edit

| To change | Edit |
|---|---|
| Authors and affiliations (named manuscript) | `authors.tex` |
| Authors on the title page | `authors_titlepage.tex`, and the bracketed fields in `title_page.tex` |
| Contributions, funding, competing interests, acknowledgements | `author_declarations.tex` |
| Title, keywords, journal name | `main.tex` (also the title in `title_page.tex`) |
| Abstract | `sections/abstract.tex` (limit 250 words) |
| Introduction, Methods, Results, Discussion | `sections/introduction.tex`, `methods.tex`, `results.tex`, `discussion.tex` (limit 3,000 words together) |
| Data, ethics, AI-use statements | `sections/declarations.tex` |
| Supplementary Methods and Results | `sections/supp_methods.tex`, `sections/supp_results.tex` |
| Supplementary tables and figures (captions, order) | `sections/supplement.tex` |
| TRIPOD+AI and STROBE checklists | `sections/tripod.tex`, `sections/strobe.tex` |
| References | `refs.bib` |
| Highlights | `highlights.tex` |
| Repository link | `\CodeURL` near the top of `main.tex` |

## What not to edit by hand
Everything in `generated/` is written by the analysis code (`experiments/report.py` in the code
repository): `numbers.tex` (every number in the text is a macro such as `\MlrIntAuc`), the table
bodies `tab_*.tex`, the figure PDFs and `data/*.csv` behind the pgfplots figures. If you change one
of these here, the manuscript no longer matches the results. To change a number, change the
analysis, run `make report`, and upload the new `generated/` folder.

You can freely change the wording around a macro, move a table or figure, or edit a caption (captions
are in the `sections/` files, not in `generated/`).

## Limits to keep (The Breast)
Main text 3,000 words, abstract 250 words, six tables and figures in the main text, highlights of at
most 85 characters. Current counts: see `make wordcount` in the code repository (2,986 and 250 when
this package was built).

## Before submission
Replace the placeholder names in `authors.tex`, `authors_titlepage.tex` and
`author_declarations.tex`; confirm the AI-use statement in `sections/declarations.tex`; add the
archive DOI to `sections/declarations.tex` when it exists.
