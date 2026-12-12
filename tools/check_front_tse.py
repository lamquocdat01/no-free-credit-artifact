"""P6 S4: measure the TSE limits on the RENDERED manuscript -> P6/venue_measure_tse.json (used by P6/VENUE_SPEC_TSE.md).

Checks (sources: lit/GFA_TSE.md, IEEE Author Center 'Structure your article' and 'Submission and peer review policies',
PRE_SUBMISSION_CHECKLIST_CORE C8-C12):
  pages <= 12 incl. references and biography (MOPC threshold); abstract one paragraph <= 250 words, no math, no citation;
  3-5 keywords; \\documentclass[lettersize,journal]{IEEEtran} (not compsoc); biography present (IEEEbiographynophoto,
  standard sentence, no banned titles); AI disclosure in the Acknowledgment before References, Claude (Anthropic) named,
  not on page 1; corresponding e-mail in the author footnote; byline 'Dat Lam Quoc' (never 'Lam Quoc Dat') in PDF metadata
  and text; no 'first'/'novel' claims in abstract; supplement is a separate file. Exit 1 on any FAIL.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pypdf

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "manuscript"


def text_of(pdf):
    r = pypdf.PdfReader(str(pdf))
    return r, [p.extract_text() or "" for p in r.pages]


def main():
    res = {}
    r, pages = text_of(MS / "main_tse.pdf")
    full = "\n".join(pages)
    res["pages"] = dict(value=len(pages), limit="<= 12", ok=len(pages) <= 12)
    src = (MS / "abstract_tse.tex").read_text(encoding="utf-8")
    body = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
    words = len(re.sub(r"\\[a-zA-Z]+\{?|[{}]", " ", body).split())
    res["abstract_words"] = dict(value=words, limit="<= 250, one paragraph", ok=words <= 250 and "\n\n" not in body.strip())
    res["abstract_no_math_no_cite"] = dict(value=("$" in body) or ("\\cite" in body), limit="no math, no references",
                                           ok=("$" not in body) and ("\\cite" not in body))
    bad = [w for w in ("first", "novel", "unprecedented") if re.search(rf"\b{w}\b", body, re.I)]
    res["abstract_tone"] = dict(value=bad, limit="no 'first'/'novel'", ok=not bad)
    main_src = (MS / "main_tse.tex").read_text(encoding="utf-8")
    kw = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", main_src, re.S).group(1)
    n_kw = len([k for k in kw.split(",") if k.strip()])
    res["keywords"] = dict(value=n_kw, limit="3-5", ok=3 <= n_kw <= 5)
    dc = re.search(r"\\documentclass\[([^\]]*)\]\{(\w+)\}", main_src)
    res["template"] = dict(value=f"[{dc.group(1)}]{{{dc.group(2)}}}", limit="[lettersize,journal]{IEEEtran}, no compsoc",
                           ok=dc.group(2) == "IEEEtran" and "compsoc" not in dc.group(1) and "journal" in dc.group(1))
    bio = re.search(r"\\begin\{IEEEbiographynophoto\}\{([^}]*)\}(.*?)\\end", main_src, re.S)
    banned = [w for w in ("PhD researcher", "Ph.D. candidate", "PhD candidate", "Director") if bio and w in bio.group(2)]
    res["biography"] = dict(value=bool(bio), limit="IEEEbiographynophoto, standard sentence, no banned titles",
                            ok=bool(bio) and not banned and "is a researcher with the School of Business and Technology (FSB)" in bio.group(2))
    ack_i, ref_i = full.find("ACKNOWLEDGMENT"), full.find("REFERENCES")
    if ack_i < 0:
        ack_i = full.find("Acknowledgment")
    ai_ok = ack_i > 0 and ref_i > ack_i and "Claude (Anthropic)" in full[ack_i:ref_i] and "Claude" not in pages[0]
    res["ai_disclosure"] = dict(value=dict(ack_pos=ack_i, ref_pos=ref_i), limit="Acknowledgment before References; Claude (Anthropic) named; not on page 1",
                                ok=bool(ai_ok))
    res["corresponding_email"] = dict(value="lamquocdat@gmail.com" in pages[0], limit="e-mail in author footnote (page 1)",
                                      ok="lamquocdat@gmail.com" in pages[0])
    meta_author = (r.metadata or {}).get("/Author", "")
    by_ok = meta_author == "Dat Lam Quoc" and "Lam Quoc Dat" not in full and "Dat Lam Quoc" in pages[0].replace("\n", " ")
    res["byline"] = dict(value=dict(pdfauthor=meta_author), limit="Dat Lam Quoc everywhere; never Lam Quoc Dat", ok=bool(by_ok))
    sr, sp = text_of(MS / "supplement_tse.pdf")
    sfull = "\n".join(sp)
    res["supplement"] = dict(value=len(sp), limit="separate file, no page limit; byline Dat Lam Quoc",
                             ok="Lam Quoc Dat" not in sfull and (sr.metadata or {}).get("/Author", "") == "Dat Lam Quoc")
    res["unresolved_refs"] = dict(value=full.count("??") + sfull.count("??"), limit="0 '??' on rendered pages",
                                  ok=full.count("??") + sfull.count("??") == 0)
    res["all_ok"] = all(v["ok"] for v in res.values() if isinstance(v, dict))
    (ROOT / "P6" / "venue_measure_tse.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{'PASS' if v['ok'] else 'FAIL'}  {k}: {v['value']}  ({v['limit']})")
    sys.exit(0 if res["all_ok"] else 1)


if __name__ == "__main__":
    main()
