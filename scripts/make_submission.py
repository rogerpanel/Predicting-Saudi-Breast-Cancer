#!/usr/bin/env python3
"""Assemble the upload set for Breast Cancer Research and Treatment in dist/submission/.

    1_manuscript_latex.zip   manuscript.tex (one self-contained file: title page, abstract, text,
                             tables, declarations, references) + Fig1.pdf, Fig2.pdf, ...
    1_manuscript.pdf         the same file compiled, for checking against the journal's own PDF
    2_ESM_1.pdf              Supplementary Information (separate supplementary file)
    3_cover_letter.docx      cover letter (related file), when docs/submission/cover_letter.docx exists

Run `make paper` first: this script reads paper/main.bbl and paper/supplementary.aux.
The manuscript is flattened so that the journal's LaTeX system needs no other file: every \\input is
inlined, pgfplots figures are compiled to PDF, references to the Supplementary Information are
replaced by their numbers, and the bibliography is inlined."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flatten_tex import expand  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = ROOT / "dist" / "submission"
WORK = OUT / "manuscript_latex"
FIG = re.compile(r"% --- begin (figures/fig_\w+_pgf\.tex)\n.*?% --- end \1\n", re.S)


def run(cmd: list[str], cwd: Path) -> None:
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(cmd)}\n{r.stdout[-3000:]}")


def main() -> int:
    for need in ("main.bbl", "supplementary.aux", "supplementary.pdf"):
        if not (PAPER / need).exists():
            sys.exit(f"paper/{need} is missing: run `make paper` first")
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    src = (PAPER / "main.tex").read_text()
    src = src.replace(r"\IfFileExists{authors.tex}{\input{authors.tex}}{\input{authors_placeholder.tex}}", r"\input{authors.tex}")
    tmp = PAPER / "_flat_src.tex"
    tmp.write_text(src)
    try:
        text = expand(tmp, PAPER)
    finally:
        tmp.unlink()

    # 1. figures: compile each pgfplots figure once, then include the PDF
    names: dict[str, str] = {}
    for m in FIG.finditer(text):
        names.setdefault(m.group(1), f"Fig{len(names) + 1}")
    for path, name in names.items():
        wrapper = PAPER / f"_{name}.tex"
        wrapper.write_text("\\documentclass[border=2pt]{standalone}\n\\input{preamble.tex}\n\\begin{document}\n"
                           f"\\input{{{path}}}\n\\end{{document}}\n")
        try:
            run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={WORK}", wrapper.name], PAPER)
        finally:
            wrapper.unlink()
        shutil.move(WORK / f"_{name}.pdf", WORK / f"{name}.pdf")
        for junk in WORK.glob(f"_{name}.*"):
            junk.unlink()
    text = FIG.sub(lambda m: f"\\includegraphics{{{names[m.group(1)]}.pdf}}%\n", text)

    # 2. references to the Supplementary Information -> their numbers
    supp = dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", (PAPER / "supplementary.aux").read_text()))
    own = set(re.findall(r"\\label\{([^}]+)\}", text))
    missing = []

    def ref(m: re.Match) -> str:
        key = m.group(1)
        if key in own:
            return m.group(0)
        if key not in supp:
            missing.append(key)
            return m.group(0)
        return supp[key]

    text = re.sub(r"\\ref\{([^}]+)\}", ref, text)
    if missing:
        sys.exit(f"unresolved references: {sorted(set(missing))}")
    text = re.sub(r"\\usepackage\{xr\}\n", "", text)
    text = re.sub(r"\\externaldocument\{supplementary\}\n", "", text)

    # 3. bibliography inline
    bbl = (PAPER / "main.bbl").read_text()
    text, n = re.subn(r"\\bibliographystyle\{[^}]+\}\s*\\bibliography\{refs\}", lambda _: bbl, text)
    assert n == 1, "bibliography commands not found"
    assert not re.search(r"^[^%\n]*\\input\{", text, re.M), "an \\input was not inlined"

    (WORK / "manuscript.tex").write_text(text)
    for _ in range(3):
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "manuscript.tex"], WORK)
    log = (WORK / "manuscript.log").read_text()
    if "undefined" in log:
        sys.exit("the flattened manuscript has undefined references or citations")
    shutil.copy(WORK / "manuscript.pdf", OUT / "1_manuscript.pdf")
    files = [WORK / "manuscript.tex"] + sorted(WORK.glob("Fig*.pdf"))
    with zipfile.ZipFile(OUT / "1_manuscript_latex.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)
    shutil.rmtree(WORK)

    shutil.copy(PAPER / "supplementary.pdf", OUT / "2_ESM_1.pdf")
    letter = ROOT / "docs" / "submission" / "cover_letter.docx"
    if letter.exists():
        shutil.copy(letter, OUT / "3_cover_letter.docx")
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
