# Overleaf project: how to use and edit

## Upload
Overleaf → New Project → Upload Project → choose `overleaf.zip`. Compiler: **pdfLaTeX** (the default).
In Menu → Main document choose the file you want to build:

| Main document | Produces |
|---|---|
| `main.tex` | the manuscript for *Breast Cancer Research and Treatment*: title page, abstract, text, tables, figures, declarations, references |
| `supplementary.tex` | the Supplementary Information (uploaded to the journal as a separate file) |
| `title_page.tex` | a separate title page, only if a journal asks for one |

`highlights.tex` and `graphical_abstract.tex` are kept from the earlier Elsevier version; this
journal does not use them.

The two documents refer to each other's tables and figures. The numbers come from the stored files
`main.aux` and `supplementary.aux`, so do not delete them. If you add, remove or reorder a table or
figure, those numbers can be out of date on Overleaf; rebuild on a computer with `make paper` to be
sure, and use `make submission` to produce the files for upload.

The figures are drawn by LaTeX (pgfplots), so the first compile takes one to two minutes. If a free
Overleaf plan times out, switch Menu → Compile mode to *Fast [draft]* while editing.

## What to edit

| To change | Edit |
|---|---|
| Author, affiliation, e-mail, ORCID | `authors.tex` |
| Authors on the title page | `authors_titlepage.tex`, and the bracketed fields in `title_page.tex` |
| Funding, competing interests, author contributions | `author_declarations.tex` |
| Title, keywords | `main.tex` (title also in `supplementary.tex` and `title_page.tex`) |
| Abstract | `sections/abstract.tex` (limit 250 words) |
| Introduction, Methods, Results, Discussion | `sections/introduction.tex`, `methods.tex`, `results.tex`, `discussion.tex` (kept under 3,000 words together) |
| Data, ethics, consent, AI-use statements | `sections/declarations.tex` |
| Supplementary Methods and Results | `sections/supp_methods.tex`, `sections/supp_results.tex` |
| Supplementary tables and figures (captions, order) | `sections/supplement.tex` |
| TRIPOD+AI and STROBE checklists | `sections/tripod.tex`, `sections/strobe.tex` |
| References | `refs.bib` |
| Repository link | `\CodeURL` near the top of `main.tex` |

## What not to edit by hand
Everything in `generated/` is written by the analysis code (`experiments/report.py` in the code
repository): `numbers.tex` (every number in the text is a macro such as `\MlrIntAuc`), the table
bodies `tab_*.tex`, the figure PDFs and `data/*.csv` behind the pgfplots figures. If you change one
of these here, the manuscript no longer matches the results. To change a number, change the
analysis, run `make report`, and upload the new `generated/` folder.

You can freely change the wording around a macro, move a table or figure, or edit a caption (captions
are in the `sections/` files, not in `generated/`).

## Limits to keep
Abstract 250 words with the headings Purpose, Methods, Results, Conclusion. The main text is kept
under 3,000 words with six tables and figures. Check the journal's current instructions before
submission. Current counts: see `make wordcount` in the code repository (2,986 and 250 when
this package was built).

## Before submission
Check the author details in `authors.tex`, `authors_titlepage.tex` and
`author_declarations.tex`; confirm the AI-use statement in `sections/declarations.tex`; add the
archive DOI to `sections/declarations.tex` when it exists.
