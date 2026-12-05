#!/usr/bin/env python3
"""Word counts for the submission limits (abstract <= 250 words for Breast Cancer Research and Treatment; main text kept <= 3,000 by choice).

Number macros from paper/generated/numbers.tex are expanded first, so generated numbers count as
words. Floats (tables, figures and their captions), citations and labels are excluded. Uses
``texcount`` when it is installed and prints a plain detex count as a cross-check.

    python scripts/wordcount.py            # exit code 1 if a limit is exceeded"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEC = ROOT / "paper" / "sections"
MAIN = ["introduction", "methods", "results", "discussion"]
LIMITS = {"main text": 3000, "abstract": 250}


def macros() -> dict[str, str]:
    out = {}
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", (ROOT / "paper" / "generated" / "numbers.tex").read_text(), re.M):
        out[m.group(1)] = m.group(2)
    return out


def expand(text: str, mac: dict[str, str]) -> str:
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\begin\{(table|figure)\*?\}.*?\\end\{\1\*?\}", " ", text, flags=re.S)
    for _ in range(3):
        text = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: mac[m.group(1)] if m.group(1) in mac else m.group(0), text)
    return text


def plain_count(text: str) -> int:
    t = re.sub(r"\\(cite[a-z]*|ref|label|eqref|path|url)\*?(\[[^\]]*\])*\{[^}]*\}", " ", text)
    t = re.sub(r"\\(begin|end)\{[^}]*\}(\[[^\]]*\])?", " ", t)
    t = re.sub(r"\$[^$]*\$", " X ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"[{}~]", " ", t).replace("--", "-")
    return len([w for w in t.split() if re.search(r"[A-Za-z0-9]", w)])


def texcount(text: str) -> int | None:
    if not shutil.which("texcount"):
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".tex", delete=False) as f:
        f.write("\\begin{document}\n" + text + "\n\\end{document}\n")
    r = subprocess.run(["texcount", "-1", "-sum", "-utf8", f.name], capture_output=True, text=True)
    m = re.match(r"\s*(\d+)", r.stdout)
    return int(m.group(1)) if m else None


def main() -> int:
    mac = macros()
    parts = {s: expand((SEC / f"{s}.tex").read_text(), mac) for s in MAIN + ["abstract"]}
    bad = 0
    rows = [(s, parts[s]) for s in MAIN] + [("main text", "\n".join(parts[s] for s in MAIN)), ("abstract", parts["abstract"])]
    for name, text in rows:
        tc, pc = texcount(text), plain_count(text)
        n = tc if tc is not None else pc
        lim = LIMITS.get(name)
        flag = "" if lim is None else ("  OK" if max(n, pc) <= lim else f"  OVER the limit of {lim}")
        bad += bool(lim and max(n, pc) > lim)
        print(f"{name:13s} texcount {str(tc):>5s}   plain {pc:5d}{'' if lim is None else f'   limit {lim}'}{flag}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
