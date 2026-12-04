#!/usr/bin/env python3
"""V1 automated reference check (RUNBOOK_v0.2 S18).

For every entry in paper/refs.bib that has a DOI, fetch the Crossref record
(https://api.crossref.org/works/<doi>) and compare title, first-author surname, year and journal.
Also lists entries that are never cited in the manuscript sources, and cited keys with no entry.

    python scripts/check_refs.py            # writes docs/citation_report_v2.md; exit code 1 on mismatch

DataCite DOIs (datasets: 10.24432/..., 10.7937/..., 10.5281/...) are not in Crossref; they are
reported as "not in Crossref (dataset DOI)" and do not count as mismatches."""
from __future__ import annotations

import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIB = ROOT / "paper" / "refs.bib"
OUT = ROOT / "docs" / "citation_report_v2.md"
DATACITE_PREFIXES = ("10.24432/", "10.7937/", "10.5281/", "10.48550/")


def norm(s: str) -> str:
    s = re.sub(r"\\[a-zA-Z]+\s*|[{}$\\]", "", s or "")
    s = re.sub(r"<[^>]+>", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_bib(text: str) -> dict[str, dict]:
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,", text):
        start, depth, i = m.end(), 1, m.end()
        while depth and i < len(text):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        body = text[start:i - 1]
        f = {"_type": m.group(1).lower()}
        for fm in re.finditer(r"(\w+)\s*=\s*", body):
            j = fm.end()
            if j >= len(body):
                continue
            if body[j] == "{":
                d, k = 1, j + 1
                while d and k < len(body):
                    d += {"{": 1, "}": -1}.get(body[k], 0)
                    k += 1
                val = body[j + 1:k - 1]
            elif body[j] == '"':
                k = body.index('"', j + 1)
                val = body[j + 1:k]
            else:
                val = re.match(r"[^,\n]*", body[j:]).group(0)
            f.setdefault(fm.group(1).lower(), " ".join(val.split()))
        entries[m.group(2)] = f
    return entries


def first_author(author: str) -> str:
    a = re.split(r"\s+and\s+", author or "")[0].strip()
    a = a.strip("{}")
    return norm(a.split(",")[0] if "," in a else a.split()[-1] if a.split() else "")


def crossref(doi: str):
    url = "https://api.crossref.org/works/" + urllib.parse.quote(doi, safe="/")
    req = urllib.request.Request(url, headers={"User-Agent": "refcheck/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)["message"]
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            time.sleep(2 * (attempt + 1))
        except Exception:  # noqa: BLE001
            time.sleep(2 * (attempt + 1))
    return "error"


def cited_keys() -> set[str]:
    keys = set()
    for f in list((ROOT / "paper").glob("*.tex")) + list((ROOT / "paper" / "sections").glob("*.tex")) + \
            list((ROOT / "paper" / "figures").glob("*.tex")):
        for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", f.read_text()):
            keys |= {k.strip() for k in m.group(1).split(",") if k.strip()}
    return keys


def sim(a, b):
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def main() -> int:
    entries = parse_bib(BIB.read_text())
    cited = cited_keys()
    rows, n_bad, n_ok, n_nodoi, n_dc, n_err = [], 0, 0, 0, 0, 0
    for key, f in entries.items():
        doi = (f.get("doi") or "").strip()
        if not doi:
            n_nodoi += 1
            rows.append((key, "no DOI", "not checked automatically"))
            continue
        if doi.lower().startswith(DATACITE_PREFIXES):
            n_dc += 1
            rows.append((key, "not in Crossref (dataset/preprint DOI)", doi))
            continue
        rec = crossref(doi)
        if rec == "error":
            n_err += 1
            rows.append((key, "LOOKUP FAILED", doi))
            continue
        if rec is None:
            n_bad += 1
            rows.append((key, "MISMATCH", f"DOI {doi} not found in Crossref"))
            continue
        problems = []
        ctitle = (rec.get("title") or [""])[0]
        cfull = ctitle + (": " + rec["subtitle"][0] if rec.get("subtitle") else "")   # Crossref may split the subtitle
        if max(sim(f.get("title", ""), ctitle), sim(f.get("title", ""), cfull)) < 0.90:
            problems.append(f"title: bib \u201c{f.get('title', '')}\u201d vs Crossref \u201c{ctitle}\u201d")
        cauth = rec.get("author") or []
        # Crossref sometimes lists a consortium ("name" without "family") before the first person
        people = [norm(a["family"]) for a in cauth if a.get("family")]
        cfam = people[0] if people else ""
        bfam = first_author(f.get("author", ""))
        if cfam and bfam and cfam != bfam and cfam not in bfam and bfam not in cfam:
            problems.append(f"first author: bib {bfam} vs Crossref {cfam}")
        years = {str(p[0]) for k in ("published-print", "published-online", "published", "issued")
                 if (p := (rec.get(k) or {}).get("date-parts", [[None]])[0]) and p[0]}
        if f.get("year") and years and f["year"] not in years:
            problems.append(f"year: bib {f['year']} vs Crossref {'/'.join(sorted(years))}")
        cj = (rec.get("container-title") or [""])[0]
        bj = f.get("journal") or f.get("booktitle") or ""
        # a book chapter has two container titles (book and series): accept a match on any of them
        cjs = (rec.get("container-title") or [cj]) + (rec.get("short-container-title") or [])
        bjs = [x for x in (bj, f.get("series")) if x]
        if bj and cj and max(sim(x, c) for c in cjs for x in bjs) < 0.75 and norm(cj) not in norm(bj) and norm(bj) not in norm(cj):
            problems.append(f"journal: bib \u201c{bj}\u201d vs Crossref \u201c{cj}\u201d")
        if problems:
            n_bad += 1
            rows.append((key, "MISMATCH", "; ".join(problems)))
        else:
            n_ok += 1
            rows.append((key, "verified", doi))
        time.sleep(0.05)
    uncited = sorted(set(entries) - cited)
    missing = sorted(cited - set(entries))
    lines = ["# Citation verification report (V1, automated)", "",
             f"Generated by `scripts/check_refs.py` on {time.strftime('%Y-%m-%d')} against the Crossref REST API.", "",
             f"- entries: {len(entries)}; verified against Crossref: {n_ok}; **mismatches: {n_bad}**; "
             f"lookup failures: {n_err}; dataset/preprint DOIs outside Crossref: {n_dc}; without DOI: {n_nodoi}",
             f"- entries never cited in the manuscript sources: {len(uncited)}" + (f" ({', '.join(uncited)})" if uncited else ""),
             f"- cited keys with no entry: {len(missing)}" + (f" ({', '.join(missing)})" if missing else ""), "",
             "Compared fields: title (similarity >= 0.90 after normalisation), first-author surname, year "
             "(print or online), journal/container title.", "",
             "| Key | Status | Detail |", "|---|---|---|"]
    lines += [f"| {k} | {s} | {d.replace('|', '/')} |" for k, s, d in rows]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{n_ok} verified, {n_bad} mismatches, {n_err} lookup failures, {n_dc} outside Crossref, {n_nodoi} without DOI; "
          f"{len(uncited)} uncited, {len(missing)} missing -> {OUT.relative_to(ROOT)}")
    return 1 if (n_bad or n_err or missing) else 0


if __name__ == "__main__":
    sys.exit(main())
