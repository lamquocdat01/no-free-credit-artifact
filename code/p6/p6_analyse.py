"""P6 analysis (PREREG_17_P6 sections 2-7): E5 (SUT1 vs SUT2), E6 (grid + challenged point OP_c), E7 (null-twin), checks.

Inputs
  SUT1 twin : results/gstar_frames_twin_c0_main.parquet (v1.2 C0 twins, main scenes, a256)
  SUT1 real : results/p6/real_sut1dump (v1.2 dumps through the P6 path; validated equal to the v1.2 hit flags)
  SUT2 twin : results/twin_p6_sut2/frames_*.parquet (C0 twins rebuilt with SUT2)
  SUT2 real : results/p6/real_sut2
  null      : results/p6/null (one deterministic null-twin per event, both SUTs)
Output: results/p6_e5_e7.json (all cells), printed summary.
Usage: python p6_analyse.py [--pilot]    (--pilot: SUT2 real side of the 5 pilot scenes only)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p6_common as pc  # noqa: E402
from a2_operating_points import n_required  # noqa: E402
from c4_power import ucp  # noqa: E402
from common import RESULTS, dump  # noqa: E402
from m4_exchange_rate import point, twin_cost, video_frames  # noqa: E402
from w0_exchange_rate_v2 import summarise  # noqa: E402

DELTA = 0.05
SEEDS = [42, 43, 44, 45, 46]
B = 1000
N_MIN, P_CHAL = 30, 0.05
MC_N = 100_000


def main_videos():
    return {s[2] for s in pc.main_scenes()}


def category_map():
    return {v: (c if c else "LASIESTA") for _, c, v in pc.main_scenes()}


def load_real(name):
    R = pc.load_dir(pc.P6 / f"real_{name}")
    return R[R.video.isin(main_videos())]


def twin_table(sut):
    if sut == "SUT1":
        T = pd.read_parquet(RESULTS / "gstar_frames_twin_c0_main.parquet")
    else:
        T = pc.load_dir(RESULTS / "twin_p6_sut2")
    T = T[T.video.isin(main_videos()) & T.def_a256.astype(bool)]
    return T[["dataset", "video", "event_id", "variant", "frame", "twin_hit"]]


def null_table(sut):
    N = pc.load_dir(pc.P6 / "null")
    N = N[N.video.isin(main_videos())]
    return N.rename(columns={f"twin_hit_{sut}": "twin_hit"})[["dataset", "video", "event_id", "variant", "frame", "twin_hit"]]


def sut2_cost():
    sec = {}
    p = RESULTS / "p6_twin_sut2.out"
    if p.exists():
        for line in open(p, encoding="utf-8", errors="replace"):
            m = re.search(r"twin_p6_sut2[\\/]frames_([^_]+)__(.+)\.parquet (\d+) rows (\d+)s", line)
            if m:
                sec[m.group(2)] = int(m.group(4))
    return sec


# ------------------------------------------------------------------------------------------------ per-event cells
def ev_frame(rows, K, h_max, rule):
    out = []
    for r in rows:
        if r["duration"] < pc.D_MIN or (h_max is not None and r["h_med"] > h_max):
            continue
        rm = ~r[f"rh{K}"]
        tc = r[f"th{K}"].sum(0) >= rule
        disc = rm & tc
        assert np.all(rm <= (~tc) | disc)
        out.append(dict(video=r["video"], event_id=r["event_id"], p_w=float(rm.any()), q_w=float((~tc).any()),
                        D_w=float(disc.any()), p=float(rm.mean()), q=float((~tc).mean()), x=float(disc.mean()),
                        dis=float((rm ^ ~tc).mean()), _rm=rm, _tm=~tc, _disc=disc))
    return pd.DataFrame(out)


def boot(ev, fn):
    """Scene bootstrap, B per seed, 5 seeds: returns per-seed 95% percentile CIs and the union interval."""
    vids = ev.video.unique()
    groups = {v: ev[ev.video == v] for v in vids}
    cis = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        vals = []
        for _ in range(B):
            s = rng.choice(vids, len(vids), replace=True)
            vals.append(fn(pd.concat([groups[v] for v in s], ignore_index=True)))
        cis.append([float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))])
    return dict(per_seed=cis, union=[min(c[0] for c in cis), max(c[1] for c in cis)])


def mc_c3(ev, seed):
    """100,000 (event, phase) draws: count draws where the field misses, the twin does not miss and the draw is not counted
    as discordant (must be 0: the cell form of p <= q + D). Discordance is read from the stored discordance cells."""
    rng = np.random.default_rng(seed)
    i = rng.integers(len(ev), size=MC_N)
    bad = 0
    for k, cnt in zip(*np.unique(i, return_counts=True)):
        rm, tm, ds = ev._rm.values[k], ev._tm.values[k], ev._disc.values[k]
        ph = rng.integers(len(rm), size=int(cnt))
        bad += int(np.sum(rm[ph] & ~tm[ph] & ~ds[ph]))
    return bad


def cell(rows, K, h_max, frames, cost, rule=2, with_exchange=True, with_boot=False):
    ev = ev_frame(rows, K, h_max, rule)
    if not len(ev):
        return dict(N=0)
    N, m = len(ev), ev.video.nunique()
    Dw = int(ev.D_w.sum())
    J = int((ev.groupby("video").D_w.max() > 0).sum())
    p_w = float(ev.p_w.mean())
    rec = dict(K=K, h_max=h_max, d_min=pc.D_MIN, eps=pc.EPS, N=N, m=m,
               p_w=dict(num=int(ev.p_w.sum()), den=N, value=p_w), q_w=dict(num=int(ev.q_w.sum()), den=N, value=float(ev.q_w.mean())),
               D_w=dict(num=Dw, den=N, value=Dw / N), U_fleet=float(ucp(Dw, N)), J=dict(num=J, den=m), U_pop=float(ucp(J, m)),
               n_cam_worst=n_required(p_w, pc.EPS),
               expected=dict(p=float(ev.p.mean()), q=float(ev.q.mean()), D=float(ev.x.mean()), disagreement=float(ev.dis.mean()),
                             U_fleet=float(ucp(float(ev.x.sum()), N)), n_cam=n_required(float(ev.p.mean()), pc.EPS)),
               check_p_le_q_plus_D=bool((ev.p_w <= ev.q_w + ev.D_w + 1e-12).all()),
               mc_c3_violations={str(s): mc_c3(ev, s) for s in SEEDS})
    if with_boot:
        rec["boot_p_w"] = boot(ev, lambda d: d.p_w.mean())
        rec["boot_q_w"] = boot(ev, lambda d: d.q_w.mean())
    if with_exchange and rule == 2:
        sub = [r for r in rows if h_max is None or r["h_med"] <= h_max]
        g, recs = point(sub, pc.D_MIN, K, pc.EPS, frames, cost)
        s = summarise(g, recs)
        rec["exchange"] = dict(p_main=g["p_main"], n_direct=g["n_direct_at_p_main"], J=g["J"],
                               **{t: dict(cameras_saving=s[t]["cameras_saving"], m=s[t]["m"],
                                          saved_median=s[t]["events_saved_per_camera"]["median"],
                                          saved_iqr=s[t]["events_saved_per_camera"]["iqr"],
                                          cameras_twin_ok=g[t]["cameras_twin_ok"]) for t in ("q_known", "q_finite")})
        # worst-phase exchange (f1 rule) and false acceptances
        S = ev.groupby("video").agg(p_w=("p_w", "mean"), q_w=("q_w", "mean"), w=("D_w", "max"))
        nd = n_required(p_w, pc.EPS)
        acc = fa = 0
        for v, r in S.iterrows():
            U = float(ucp(J - int(r.w), m - 1, DELTA / 2))
            ok = bool(r.q_w + U <= pc.EPS)
            acc += ok
            fa += bool(ok and r.p_w > pc.EPS)
        rec["exchange_worst"] = dict(n_direct=nd, cameras_accepted=acc, m=m, false_accept=fa)
    return rec


def null_cell(rows_real_null, K, h_max):
    ev = ev_frame(rows_real_null, K, h_max, 1)
    if not len(ev):
        return dict(N=0)
    # PREREG 5: D_null = mean_e share of phases with |rm - nm|; Delta = mean nm - mean rm (uniform phase)
    D_null = float(ev.dis.mean())
    delta = float(ev.q.mean() - ev.p.mean())
    bt = boot(ev, lambda d: d.q.mean() - d.p.mean())
    ci = bt["union"]
    return dict(K=K, h_max=h_max, N=len(ev), m=int(ev.video.nunique()), D_null=D_null, Delta=delta, Delta_ci95_union=ci,
                Delta_ci95_per_seed=bt["per_seed"], p=float(ev.p.mean()), q_null=float(ev.q.mean()),
                p_w=float(ev.p_w.mean()), q_null_w=float(ev.q_w.mean()), D_w=int(ev.D_w.sum()),
                pass_D=bool(D_null <= 0.02), pass_ci=bool(ci[0] <= 0 <= ci[1]))


def main():
    pilot = "--pilot" in sys.argv
    cat = category_map()
    frames = video_frames()
    if pilot:
        R2 = load_real("sut2_pilot")
        E = pc.events()
        out = {}
        for v, g in R2.groupby("video"):
            ev = E[(E.video == v) & (E.duration >= pc.D_MIN)]
            rh = pc.real_hits_from_table(g)
            misses = 0
            for e in ev.itertuples():
                fr = rh.get((e.dataset, v, int(e.event_id)), np.array([], int))
                misses += int(len(set(fr % 16)) < 16)
            out[v] = dict(events_OP=len(ev), real_miss_worst_SUT2=misses, frames=int(len(g)),
                          hit_rate_SUT2=float(g.real_hit.mean()), hit_rate_SUT1=float(g.v12_hit.mean()))
        tot_e = sum(o["events_OP"] for o in out.values())
        tot_m = sum(o["real_miss_worst_SUT2"] for o in out.values())
        res = dict(scenes=out, OP_events=tot_e, OP_worst_misses_SUT2=tot_m, p_w_SUT2=(tot_m / tot_e if tot_e else None))
        dump(res, "p6_pilot.json")
        print(res)
        return
    res = dict(meta=dict(doc=__doc__.split("Usage")[0].strip(), prereg="prereg/PREREG_17_P6.md (tag prereg-17-p6)",
                         seeds=SEEDS, B=B, mc=MC_N, grid=pc.GRID, N_min=N_MIN, p_challenge=P_CHAL), sut={})
    rows, costs = {}, {"SUT1": twin_cost(), "SUT2": sut2_cost()}
    reals = {"SUT1": load_real("sut1dump"), "SUT2": load_real("sut2")}
    for sut in ("SUT1", "SUT2"):
        RH = pc.real_hits_from_table(reals[sut])
        rows[sut] = pc.rows_from_tables(twin_table(sut), RH, 3, cat)
        res["sut"][sut] = dict(n_events=len(rows[sut]), n_scenes=len({r["video"] for r in rows[sut]}),
                               grid=[cell(rows[sut], K, h, frames, costs[sut]) for K, h in pc.GRID])
    # E6 selection rule
    opc = None
    for i, (K, h) in enumerate(pc.GRID):
        c1, c2 = res["sut"]["SUT1"]["grid"][i], res["sut"]["SUT2"]["grid"][i]
        if min(c1["N"], c2["N"]) >= N_MIN and max(c1["p_w"]["value"], c2["p_w"]["value"]) > P_CHAL:
            opc = dict(index=i, K=K, h_max=h)
            break
    res["OP_c"] = opc
    pts = {"OP*": (16, None)}
    if opc:
        pts["OP_c"] = (opc["K"], opc["h_max"])
    for sut in ("SUT1", "SUT2"):
        res["sut"][sut]["points"] = {n: cell(rows[sut], K, h, frames, costs[sut], with_boot=True) for n, (K, h) in pts.items()}
    # E7 null-twin
    res["null"] = {}
    for sut in ("SUT1", "SUT2"):
        rn = pc.rows_from_tables(null_table(sut), pc.real_hits_from_table(reals[sut]), 1, cat)
        rec = {n: null_cell(rn, K, h) for n, (K, h) in pts.items()}
        rec["sens_K1_all"] = null_cell([dict(r, duration=max(r["duration"], pc.D_MIN)) for r in rn], 1, None)
        rec["PASS"] = bool(all(rec[n]["pass_D"] and rec[n]["pass_ci"] for n in pts))
        res["null"][sut] = rec
    # hard gate 2 (PREREG 7)
    rev = []
    for sut in ("SUT1", "SUT2"):
        for n, c in res["sut"][sut]["points"].items():
            ex = c["exchange"]["q_finite"]
            if ex["cameras_saving"] > ex["m"] / 2:
                rev.append(f"{sut} {n}: twin as built saves for the median camera ({ex['cameras_saving']}/{ex['m']})")
            if not c["check_p_le_q_plus_D"] or any(c["mc_c3_violations"].values()):
                rev.append(f"{sut} {n}: C3 check failed")
    res["main_sentence_reversed"] = dict(reversed=bool(rev), reasons=rev)
    for sut in res["sut"]:
        for c in res["sut"][sut]["grid"] + list(res["sut"][sut]["points"].values()):
            c.pop("_rm", None)
    dump(res, "p6_e5_e7.json")
    for sut in ("SUT1", "SUT2"):
        print(sut, "events", res["sut"][sut]["n_events"])
        for c in res["sut"][sut]["grid"]:
            if c["N"]:
                print(f"  K{c['K']} h<={c['h_max']} N={c['N']} m={c['m']} p_w={c['p_w']['num']}/{c['N']} q_w={c['q_w']['num']} "
                      f"Dw={c['D_w']['num']} J={c['J']['num']}/{c['m']} Upop={c['U_pop']:.3f} ncam={c['n_cam_worst']} "
                      f"fin_save={c['exchange']['q_finite']['cameras_saving']} known_save={c['exchange']['q_known']['cameras_saving']} "
                      f"med_known={c['exchange']['q_known']['saved_median']} fa={c['exchange_worst']['false_accept']}")
    print("OP_c", opc)
    for sut, r in res["null"].items():
        print("null", sut, {k: (v if not isinstance(v, dict) else {kk: v[kk] for kk in ("N", "D_null", "Delta", "Delta_ci95_union", "p", "q_null")})
                            for k, v in r.items()})
    print("reversed", res["main_sentence_reversed"])


if __name__ == "__main__":
    main()
