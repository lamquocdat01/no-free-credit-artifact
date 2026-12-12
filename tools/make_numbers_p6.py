"""P6: every new number of the TSE version -> manuscript/numbers_p6.tex (one macro each, prefix \\nPsix, with its source),
and the E5-E7 tables -> manuscript/tab_p6_main.tex (main text), manuscript/tab_p6_grid.tex (supplement).
Sources: results/p6_e5_e7.json (code/p6/p6_analyse.py), results/p6/real_sut1dump (validation), prereg/PREREG_17_P6.sha256,
results/p6_run.log (CPU time). Usage: python tools/make_numbers_p6.py [--check]   (--check: regenerate and compare, exit 1 on any difference)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data" / "results"
MS = ROOT / "manuscript"
SUTS = {"SUT1": "One", "SUT2": "Two"}
PTS = {"OP*": "Ops", "OP_c": "Opc"}


def pct(x, d=1):
    return f"{100 * x:.{d}f}\\%"


def frac(num, den):
    return f"{num}/{den}"


def build():
    R = json.load(open(RES / "p6_e5_e7.json", encoding="utf-8"))
    M = []

    def add(name, val, src):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        M.append((name, str(val), src))

    # validation and design
    V = pd.concat([pd.read_parquet(p) for p in sorted((RES / "p6" / "real_sut1dump").glob("frames_*.parquet"))])
    add("PsixRealFrames", f"{len(V):,}".replace(",", "{,}"), "foreground frames of the static-domain events (p6/real_sut1dump)")
    add("PsixValidMismatch", int((V.real_hit != V.v12_hit).sum()), "P6 path with SUT1 dumps vs v1.2 hit flags")
    h = (ROOT / "prereg" / "PREREG_17_P6.sha256").read_text().split()[0]
    add("PsixPreregHash", f"\\texttt{{{h[:12]}}}", "prereg/PREREG_17_P6.sha256 (first 12 hex)")
    opc = R["OP_c"]
    add("PsixOpcExists", "yes" if opc else "no", "p6_e5_e7.OP_c")
    if opc:
        add("PsixOpcK", opc["K"], "p6_e5_e7.OP_c.K")
        add("PsixOpcH", "\\infty" if opc["h_max"] is None else opc["h_max"], "p6_e5_e7.OP_c.h_max (px)")
        add("PsixOpcIndex", opc["index"] + 1, "position of OP_c in the pre-registered grid order (1-based)")
    for sut, S in SUTS.items():
        add(f"Psix{S}Events", R["sut"][sut]["n_events"], f"{sut} events with twins (a256, static)")
        for pt, P in PTS.items():
            c = R["sut"][sut]["points"].get(pt)
            if not c:
                continue
            k = f"Psix{S}{P}"
            add(k + "N", c["N"], f"{sut} {pt} events")
            add(k + "M", c["m"], f"{sut} {pt} scenes")
            add(k + "Pw", frac(c["p_w"]["num"], c["N"]), f"{sut} {pt} worst-phase field misses / events")
            add(k + "PwPct", pct(c["p_w"]["value"]), f"{sut} {pt} worst-phase field miss rate")
            add(k + "Qw", frac(c["q_w"]["num"], c["N"]), f"{sut} {pt} worst-phase twin misses / events")
            add(k + "QwPct", pct(c["q_w"]["value"]), f"{sut} {pt} worst-phase twin miss rate")
            add(k + "Dw", c["D_w"]["num"], f"{sut} {pt} discordant events (worst phase)")
            add(k + "J", c["J"]["num"], f"{sut} {pt} scenes with a discordant event")
            add(k + "Ufleet", pct(c["U_fleet"]), f"{sut} {pt} U_CP(X,N)")
            add(k + "Upop", pct(c["U_pop"]), f"{sut} {pt} U_CP(J,m)")
            add(k + "Ncam", c["n_cam_worst"] if c["n_cam_worst"] is not None else "--", f"{sut} {pt} n_direct at worst-phase p")
            add(k + "Pexp", pct(c["expected"]["p"]), f"{sut} {pt} phase-averaged field miss rate")
            add(k + "Qexp", pct(c["expected"]["q"]), f"{sut} {pt} phase-averaged twin miss rate")
            ex = c["exchange"]
            add(k + "NdirExp", ex["n_direct"] if ex["n_direct"] is not None else "--", f"{sut} {pt} n_direct at phase-averaged p")
            add(k + "CamKnown", ex["q_known"]["cameras_saving"], f"{sut} {pt} cameras saving, twin to convergence")
            add(k + "SavedKnown", f"{ex['q_known']['saved_median']:.0f}", f"{sut} {pt} median events saved, twin to convergence")
            add(k + "CamFin", ex["q_finite"]["cameras_saving"], f"{sut} {pt} cameras saving, twin as built")
            add(k + "SavedFin", f"{ex['q_finite']['saved_median']:.0f}", f"{sut} {pt} median events saved, twin as built")
            ew = c["exchange_worst"]
            add(k + "AccW", ew["cameras_accepted"], f"{sut} {pt} cameras accepted (worst phase, q known)")
            add(k + "FaW", ew["false_accept"], f"{sut} {pt} false acceptances (worst phase)")
            add(k + "McViol", sum(c["mc_c3_violations"].values()), f"{sut} {pt} MC draws violating p<=q+D (5 seeds x 100000)")
            bp = c["boot_p_w"]["union"]
            add(k + "PwCi", f"[{pct(bp[0])}, {pct(bp[1])}]", f"{sut} {pt} scene-bootstrap 95% CI of worst-phase p (union, 5 seeds)")
        n = R["null"][sut]
        add(f"PsixNull{S}Verdict", "PASS" if n["PASS"] else "FAIL", f"{sut} null-twin verdict (PREREG 5)")
        for pt, P in PTS.items():
            c = n.get(pt)
            if not c:
                continue
            k = f"PsixNull{S}{P}"
            add(k + "N", c["N"], f"{sut} {pt} null-twin events")
            add(k + "D", pct(c["D_null"], 2), f"{sut} {pt} D_null")
            add(k + "Delta", f"{100 * c['Delta']:+.2f}", f"{sut} {pt} Delta = q_null - p (percentage points)")
            add(k + "Ci", f"[{100 * c['Delta_ci95_union'][0]:+.2f}, {100 * c['Delta_ci95_union'][1]:+.2f}]", f"{sut} {pt} 95% CI of Delta (pp)")
            add(k + "Pw", frac(round(c["p_w"] * c["N"]), c["N"]), f"{sut} {pt} worst-phase field misses")
            add(k + "Qw", frac(round(c["q_null_w"] * c["N"]), c["N"]), f"{sut} {pt} worst-phase null-twin misses")
            ps = c["Delta_ci95_per_seed"]
            add(k + "SeedsExcl", sum(1 for lo, hi in ps if not (lo <= 0 <= hi)), f"{sut} {pt} seeds (of {len(ps)}) whose CI excludes 0")
            add(k + "Lo", f"{100 * c['Delta_ci95_union'][0]:+.2f}", f"{sut} {pt} lower end of the widest CI (pp)")
        s = n["sens_K1_all"]
        add(f"PsixNull{S}KoneD", pct(s["D_null"], 2), f"{sut} null-twin D at K=1, all events (sensitivity)")
        add(f"PsixNull{S}KoneN", s["N"], f"{sut} null-twin events at K=1 (sensitivity)")
    rv = R["main_sentence_reversed"]
    add("PsixReversed", "yes" if rv["reversed"] else "no", "PREREG 7 decision")
    # CPU time of the P6 detector runs
    secs = {}
    for line in open(RES / "p6_run.log", encoding="utf-8"):
        m = re.search(r"END (\w+) rc=0 (\d+)s", line)
        if m:
            secs[m.group(1)] = int(m.group(2))
    for step, nm in (("real_sut2", "PsixWallReal"), ("twin_sut2", "PsixWallTwin"), ("null", "PsixWallNull")):
        if step in secs:
            add(nm, f"{secs[step] / 3600:.1f}", f"wall hours of step {step} (3 workers, results/p6_run.log)")
    # post-hoc addenda after the internal R2 review (code/p6/p6_r2_addenda.py; not pre-registered)
    ad = json.load(open(RES / "p6_r2_addenda.json", encoding="utf-8"))
    for sut, S in SUTS.items():
        for pt, P in PTS.items():
            a, k = ad["accept"][sut][pt], f"Psix{S}{P}"
            add(k + "AccLoso", a["loso"]["accepted"], f"{sut} {pt} worst-phase accepted, leave-one-scene-out (post hoc)")
            add(k + "AccLosoDisc", a["loso"]["accepted_discordant"], f"{sut} {pt} accepted cameras that are discordant (post hoc)")
            add(k + "AccFull", a["full"]["accepted"], f"{sut} {pt} worst-phase accepted, full-sample bound (post hoc)")
            add(k + "FaFull", a["full"]["false_accept"], f"{sut} {pt} false accepts, full-sample bound (post hoc)")
            r = ad["reverse"][sut][pt]
            add(k + "Rev", frac(r["num"], r["den"]), f"{sut} {pt} reverse disagreement: twin misses, field catches at every phase")
            t = ad["null_tost"][sut][pt]
            add(f"PsixNull{S}{P}Tost", f"[{100 * t['ci90_union'][0]:+.2f}, {100 * t['ci90_union'][1]:+.2f}]", f"{sut} {pt} 90% CI of Delta (pp), TOST view")
            add(f"PsixNull{S}{P}Equiv", "yes" if t["equivalent"] else "no", f"{sut} {pt} equivalent within +-2 pp (post hoc)")
    add("PsixScenesVone", json.load(open(RES / "v10_v11_compare.json", encoding="utf-8"))["versions"]["v1.0"]["m"],
        "static scenes in the first (78-scene) domain version (v10_v11_compare.json)")
    cr = json.load(open(RES / "p6d_clamp_reconcile.json", encoding="utf-8"))   # P6d reconciliation (tools/p6d_clamp_reconcile.py)
    th = lambda x: f"{x:,}".replace(",", "{,}")
    add("PsixClampRows", th(cr["clamp_pixel_rule"]), "twin frame rows with a width clamp (pixel rule, 0.5 px tolerance)")
    add("PsixAspectRows", th(cr["aspect_gt10"]), "twin frame rows with |aspect error| > 10% (Table S9 bins)")
    add("PsixFrameRows", th(cr["n_rows"]), "twin frame rows in the frame-level geometry check")
    add("PsixAspectShare", pct(cr["aspect_gt10"] / cr["n_rows"], 1), "share of twin frame rows with |aspect error| > 10%")
    add("PsixClampExtraRows", th(cr["clamp_not_aspect"]), "rows clamped by pixel rounding with |aspect error| <= 10%")
    add("PsixClampSmallW", int(cr["median_box_width_px_clamp_not_aspect"]), "median box width (px) of those rows")
    add("PsixBoxWidthAll", int(cr["median_box_width_px_all"]), "median box width (px) of all rows")
    for j in range(5):
        b = ad["bounds"][f"J{j}"]
        nm = "ZeroOneTwoThreeFour"[0:0] + ["Zero", "One", "Two", "Three", "Four"][j]
        add(f"PsixU{nm}d", pct(b["delta"], 2), f"U_CP({j},48; delta)")
        add(f"PsixU{nm}h", pct(b["delta_half"], 2), f"U_CP({j},48; delta/2)")
    return R, M


def tables(R):
    def row(sut, pt, c):
        ex = c["exchange"]
        return (f"{sut} & {pt} & {c['N']} & {c['p_w']['num']} ({pct(c['p_w']['value'])}) & {c['q_w']['num']} & {c['D_w']['num']} "
                f"& {c['J']['num']}/{c['m']} & {pct(c['U_pop'])} & {c['n_cam_worst'] if c['n_cam_worst'] is not None else '--'} "
                f"& {ex['q_known']['cameras_saving']} & {ex['q_finite']['cameras_saving']} & {c['exchange_worst']['cameras_accepted']} "
                f"& {c['exchange_worst']['false_accept']} \\\\")
    lines = []
    for sut in SUTS:
        for pt, lab in (("OP*", "\\OPs"), ("OP_c", "\\OPc")):
            c = R["sut"][sut]["points"].get(pt)
            if c:
                lines.append(row(sut, lab, c))
    main = ("% generated by tools/make_numbers_p6.py from results/p6_e5_e7.json\n\\begin{table*}[t]\n\\centering\n"
            "\\caption{Both systems under test at \\OPs{} and at the challenged point \\OPc{} of the analysis plan "
            "(static domain, worst phase, $\\delta=5\\%$). $p$, $q$: events missed in the field / by the twin at some phase; "
            "$X$: discordant events; $J/m$: scenes with a discordant event; $n_{\\mathrm{dir}}$: direct plan at the worst-phase "
            "$\\hat p$. Exchange rate (Section~\\ref{sec:rq2}): conv./built: cameras saving field tests with the twin run to "
            "convergence / as built, phase-averaged rates as in the earlier exchange-rate analysis; acc.: cameras accepted under the "
            "worst-phase rule $\\hat q_s^{\\mathrm{w}}+U_{\\delta/2}(J_{-s},m-1)\\le\\varepsilon$ (converged twin, bound computed "
            "without the camera); FA: accepted cameras whose own worst-phase field miss rate exceeds $\\varepsilon$ "
            "($\\varepsilon=20\\%$, a demonstrator target).}\n\\label{tab:p6}\n\\footnotesize\n\\setlength{\\tabcolsep}{3.5pt}\n"
            "\\begin{tabular}{@{}llrrrrrrrrrrr@{}}\n\\toprule\nSUT & point & $N$ & $p$ & $q$ & $X$ & $J/m$ & $\\UCP(J,m)$ & "
            "$n_{\\mathrm{dir}}$ & conv. & built & acc. & FA \\\\\n\\midrule\n" + "\n".join(lines) +
            "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    (MS / "tab_p6_main.tex").write_text(main, encoding="utf-8")
    g = []
    for i, (K, h) in enumerate(R["meta"]["grid"]):
        cells = []
        for sut in SUTS:
            c = R["sut"][sut]["grid"][i]
            cells.append("--" if not c["N"] else f"{c['p_w']['num']}/{c['N']} & {c['q_w']['num']} & {c['D_w']['num']} & "
                         f"{c['J']['num']}/{c['m']} & {pct(c['U_pop'])} & {c['exchange']['q_known']['cameras_saving']} & "
                         f"{c['exchange']['q_finite']['cameras_saving']}")
        mark = "$\\ast$" if R["OP_c"] and R["OP_c"]["index"] == i else ""
        hs = "$\\infty$" if h is None else str(h)
        g.append(f"{i + 1}{mark} & {K} & {hs} & " + " & ".join(cells) + " \\\\")
    sup = ("% generated by tools/make_numbers_p6.py\n\\begin{table*}[t]\n\\centering\n\\caption{Every cell of the "
           "pre-registered grid ($d_{\\min}=32$, $\\varepsilon=20\\%$, worst phase), in the registered order; $\\ast$ = the "
           "selected \\OPc. Per SUT: field misses $p$/$N$, twin misses $q$, discordant events $X$, $J/m$, $\\UCP(J,m)$, cameras "
           "saving with the twin to convergence / as built.}\n\\label{tab:p6grid}\n\\scriptsize\n\\setlength{\\tabcolsep}{2.5pt}\n"
           "\\begin{tabular}{@{}rrr|rrrrrrr|rrrrrrr@{}}\n\\toprule\n& & & \\multicolumn{7}{c|}{SUT1 (yolo26s-seg)} & "
           "\\multicolumn{7}{c}{SUT2 (yolo26n-seg)}\\\\\n\\# & $K$ & $h_{\\max}$ & $p$ & $q$ & $X$ & $J/m$ & $\\UCP$ & conv. & built & "
           "$p$ & $q$ & $X$ & $J/m$ & $\\UCP$ & conv. & built \\\\\n\\midrule\n" + "\n".join(g) +
           "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    (MS / "tab_p6_grid.tex").write_text(sup, encoding="utf-8")
    nl = []
    for sut in SUTS:
        n = R["null"][sut]
        for pt, lab in (("OP*", "\\OPs"), ("OP_c", "\\OPc")):
            c = n.get(pt)
            if c:
                ci = c["Delta_ci95_union"]
                nl.append(f"{sut} & {lab} & {c['N']} & {pct(c['p'], 2)} & {pct(c['q_null'], 2)} & {pct(c['D_null'], 2)} & "
                          f"{100 * c['Delta']:+.2f} & [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] & "
                          f"{'yes' if c['pass_D'] and c['pass_ci'] else 'no'} \\\\")
        nl.append(f"\\multicolumn{{9}}{{@{{}}l}}{{{sut}: pre-registered verdict {'PASS' if n['PASS'] else 'FAIL'}}} \\\\")
    nt = ("% generated by tools/make_numbers_p6.py\n\\begin{table}[t]\n\\centering\n\\caption{Null-twin: field miss "
          "rate $\\hat p$ and null-twin miss rate $\\hat q_{\\mathrm{null}}$ (phase-averaged), paired disagreement "
          "$D_{\\mathrm{null}}$, difference $\\Delta$ (percentage points) with its 95\\% scene-bootstrap interval (widest over five "
          "seeds). Pass: $D_{\\mathrm{null}}\\le2\\%$ and the interval contains 0.}\n\\label{tab:null}\n\\footnotesize\n"
          "\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{@{}llrrrrrrc@{}}\n\\toprule\nSUT & point & $N$ & $\\hat p$ & "
          "$\\hat q_{\\mathrm{null}}$ & $D_{\\mathrm{null}}$ & $\\Delta$ & 95\\% CI & pass \\\\\n\\midrule\n" + "\n".join(nl) +
          "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    (MS / "tab_p6_null.tex").write_text(nt, encoding="utf-8")
    return main + sup + nt


def render(M):
    out = ["% generated by tools/make_numbers_p6.py from results/p6_e5_e7.json (P6, PREREG_17_P6); do not edit by hand"]
    out += [f"\\newcommand{{\\n{n}}}{{{v}}} % {s}" for n, v, s in M]
    return "\n".join(out) + "\n"


def main():
    R, M = build()
    txt, tab = render(M), tables(R)
    p = MS / "numbers_p6.tex"
    if "--check" in sys.argv:
        old = p.read_text(encoding="utf-8")
        ok = old == txt
        print("numbers_p6.tex", "identical" if ok else "DIFFERS", f"({len(M)} macros)")
        sys.exit(0 if ok else 1)
    p.write_text(txt, encoding="utf-8")
    print(f"[write] {p} ({len(M)} macros); tab_p6_main.tex, tab_p6_grid.tex")


if __name__ == "__main__":
    main()
