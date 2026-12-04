#!/usr/bin/env python3
"""V2 blind second transcription of the published Saudi/Gulf anchors (RUNBOOK_v0.2 S19).

1. python scripts/diff_anchors.py --template docs/anchors_blind_template.yaml
   writes a copy of configs/anchors.yaml with every transcribed value blanked (keys, citations and
   DOIs kept). A second person fills it in from the source PDFs WITHOUT opening configs/anchors.yaml.
2. python scripts/diff_anchors.py docs/anchors_blind_<initials>.yaml
   compares the two transcriptions value by value and lists every discrepancy (exit code 1 if any).
   Proportions are compared to 3 decimals; counts exactly."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "configs" / "anchors.yaml"
KEEP = {"citation", "doi", "label", "setting", "source", "verified", "use", "note"}   # not transcribed numbers


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        key = f"{pre}{k}"
        if isinstance(v, dict):
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def blank(d):
    return {k: (blank(v) if isinstance(v, dict) else (v if k in KEEP else None)) for k, v in d.items()}


def main() -> int:
    ref = yaml.safe_load(REF.read_text())
    if len(sys.argv) == 3 and sys.argv[1] == "--template":
        head = ("# BLIND second transcription. Fill every null from the source paper (table/page), without\n"
                "# looking at configs/anchors.yaml. Leave null only if the paper does not report the value.\n"
                "# reader_initials: ___   date: ____-__-__\n")
        Path(sys.argv[2]).write_text(head + yaml.safe_dump(blank(ref), sort_keys=False, allow_unicode=True))
        print(f"wrote {sys.argv[2]}")
        return 0
    other = yaml.safe_load(Path(sys.argv[1]).read_text())
    a, b = flat(ref), flat(other)
    bad = 0
    for k in sorted(set(a) | set(b)):
        if k.split(".")[-1] in KEEP:
            continue
        x, y = a.get(k), b.get(k)
        same = (x == y) or (isinstance(x, (int, float)) and isinstance(y, (int, float))
                            and not isinstance(x, bool) and round(float(x), 3) == round(float(y), 3))
        if not same:
            bad += 1
            print(f"DIFF {k}: anchors.yaml={x!r}  second reader={y!r}")
    print(f"{bad} unresolved difference(s) over {len([k for k in a if k.split('.')[-1] not in KEEP])} values")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
