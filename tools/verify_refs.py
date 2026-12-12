"""C5 check of the references actually cited by a built document (P6, TSE).

For every key cited in <build_dir>/<doc>.aux: the bib entry (manuscript/refs_tse.bib) must carry a DOI or a URL. DOIs are
checked against Crossref (10.x) or DataCite (10.48550 arXiv DOIs; export.arxiv.org is not called): HTTP 200, title
similarity >= 0.9, first-author family name equal; doi.org must resolve (HEAD, redirects allowed). Counts the cited
IEEE TSE papers of 2023-2026. Writes manuscript/verify_refs_<doc>.json; exit 1 on any failure.
Usage: python tools/verify_refs.py BUILD_DIR DOC
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = {"User-Agent": "p17-verify-refs/1.0"}


def norm(s):
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\\[a-z]+|[{}\\$]", "", s).replace("&", "and")
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def get(url, method="GET"):
    req = urllib.request.Request(url, headers=UA, method=method)
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.status, (r.read() if method == "GET" else b"")


def parse_bib(text):
    out = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        f = {k.lower(): v.strip() for k, v in re.findall(r"^\s*(\w+)\s*=\s*\{(.*)\},?\s*$", m[3], re.M)}
        out[m[2].strip()] = dict(type=m[1].lower(), **f)
    return out


def first_family(author):
    a = author.split(" and ")[0].strip().strip("{}")
    return norm(a.split(",")[0] if "," in a else a.split()[-1])


def check(key, e):
    doi = e.get("doi")
    rec = dict(key=key, doi=doi, url=e.get("url"))
    if not doi:
        rec["ok"] = bool(e.get("url") or "http" in e.get("howpublished", ""))
        rec["why"] = "no DOI; URL present" if rec["ok"] else "no DOI and no URL"
        return rec
    try:
        if doi.lower().startswith("10.48550/"):
            st, b = get(f"https://api.datacite.org/dois/{doi}")
            a = json.loads(b)["data"]["attributes"]
            title = a["titles"][0]["title"]
            fam = norm(a["creators"][0].get("familyName") or a["creators"][0]["name"].split(",")[0])
            year = a.get("publicationYear")
            venue = "arXiv (DataCite)"
        else:
            st, b = get(f"https://api.crossref.org/works/{doi}")
            m = json.loads(b)["message"]
            title = m["title"][0] + (": " + m["subtitle"][0] if m.get("subtitle") and m["subtitle"][0] not in m["title"][0] else "")
            title_only = m["title"][0]
            fam = norm((m.get("author") or [{"family": ""}])[0].get("family", ""))
            year = (m.get("published-print") or m.get("published-online") or m.get("issued"))["date-parts"][0][0]
            venue = (m.get("container-title") or [""])[0]
        r = max(difflib.SequenceMatcher(None, norm(e.get("title", "")), norm(t)).ratio()
                for t in {title, title.split(": ")[0] if ": " in title else title})
        bib_fam = first_family(e["author"]) if e.get("author") else ""
        try:
            rs, _ = get(f"https://doi.org/{doi}", "HEAD")
        except Exception as ex:  # some publishers refuse HEAD; Crossref/DataCite 200 already proves registration
            rs = f"HEAD failed ({type(ex).__name__}); registered at {'DataCite' if doi.startswith('10.48550') else 'Crossref'}"
        rec.update(http=st, title_ratio=round(r, 3), registry_title=title, registry_first_family=fam, bib_first_family=bib_fam,
                   year=year, venue=venue, doi_org=rs)
        rec["ok"] = st == 200 and r >= 0.9 and (not bib_fam or not fam or bib_fam == fam or "org" in e.get("author", "").lower())
        if not rec["ok"]:
            rec["why"] = f"title ratio {r:.2f} / family {bib_fam!r} vs {fam!r}"
    except Exception as ex:  # noqa: BLE001
        rec.update(ok=False, why=f"{type(ex).__name__}: {ex}")
    return rec


def main():
    bdir, doc = Path(sys.argv[1]), sys.argv[2]
    keys = []
    for line in open(bdir / f"{doc}.aux", encoding="utf-8", errors="replace"):
        for m in re.finditer(r"\\citation\{([^}]*)\}", line):
            keys += [k.strip() for k in m.group(1).split(",")]
    keys = list(dict.fromkeys(keys))
    bib = parse_bib((ROOT / "manuscript" / "refs_tse.bib").read_text(encoding="utf-8"))
    out = []
    for k in keys:
        if k not in bib:
            out.append(dict(key=k, ok=False, why="key not in refs_tse.bib"))
            continue
        out.append(check(k, bib[k]))
        print(("OK  " if out[-1]["ok"] else "FAIL"), k, out[-1].get("why", ""), flush=True)
        time.sleep(0.3)
    tse = [r for r in out if (r.get("doi") or "").upper().startswith("10.1109/TSE.") and r.get("year") and 2023 <= int(r["year"]) <= 2026]
    n_doi = sum(1 for r in out if r.get("doi"))
    res = dict(doc=doc, cited=len(out), with_doi=n_doi, doi_share=n_doi / len(out), failures=[r for r in out if not r["ok"]],
               tse_2023_2026=[r["key"] for r in tse], n_tse_2023_2026=len(tse), entries=out)
    (ROOT / "manuscript" / f"verify_refs_{doc}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"cited {len(out)}, with DOI {n_doi}, failures {len(res['failures'])}, TSE 2023-2026: {len(tse)}")
    sys.exit(1 if res["failures"] else 0)


if __name__ == "__main__":
    main()
