"""P6 S3 post-hoc addenda (written after the internal R2 review of 12-12-2026; NOT part of the pre-registration).
Uses the same inputs as p6_analyse.py and changes none of its numbers. Writes results/p6_r2_addenda.json:
  (1) worst-phase acceptance per camera at OP* and OP_c: leave-one-scene-out bound (as in the paper) and the full-sample
      bound U(J, m; delta/2) as a contrast; accepted cameras listed with their discordance flag (R2 point 10);
  (2) reverse disagreement: events missed by the twin at some phase while the field catches at every phase (R2 point 15);
  (3) equivalence (TOST) view of the null-twin: 90% scene-bootstrap interval of Delta inside +-2 pp (R2 point 16);
  (4) bounds quoted in the text: U(J,48; delta) and U(J,48; delta/2) for J = 0..4 (R2 points 8, 9).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p6_analyse as A  # noqa: E402
import p6_common as pc  # noqa: E402
from c4_power import ucp  # noqa: E402
from common import dump  # noqa: E402

MARGIN = 0.02


def accept_lists(ev):
    S = ev.groupby("video").agg(p_w=("p_w", "mean"), q_w=("q_w", "mean"), w=("D_w", "max"))
    J, m = int((S.w > 0).sum()), len(S)
    out = {}
    for mode in ("loso", "full"):
        acc = []
        for v, r in S.iterrows():
            U = float(ucp(J - int(r.w), m - 1, A.DELTA / 2)) if mode == "loso" else float(ucp(J, m, A.DELTA / 2))
            if r.q_w + U <= pc.EPS:
                acc.append(dict(video=v, discordant=bool(r.w > 0), p_w=float(r.p_w), q_w=float(r.q_w),
                                false_accept=bool(r.p_w > pc.EPS)))
        out[mode] = dict(accepted=len(acc), false_accept=sum(a["false_accept"] for a in acc),
                         accepted_discordant=sum(a["discordant"] for a in acc), cameras=acc)
    return dict(J=J, m=m, **out)


def tost(ev):
    vids = ev.video.unique()
    groups = {v: ev[ev.video == v] for v in vids}
    cis = []
    for sd in A.SEEDS:
        rng = np.random.default_rng(sd)
        vals = []
        for _ in range(A.B):
            s = rng.choice(vids, len(vids), replace=True)
            d = [groups[v] for v in s]
            vals.append(np.mean(np.concatenate([g.q.values for g in d])) - np.mean(np.concatenate([g.p.values for g in d])))
        cis.append([float(np.percentile(vals, 5)), float(np.percentile(vals, 95))])
    union = [min(c[0] for c in cis), max(c[1] for c in cis)]
    return dict(ci90_per_seed=cis, ci90_union=union, margin=MARGIN,
                equivalent=bool(-MARGIN <= union[0] and union[1] <= MARGIN))


def main():
    cat = A.category_map()
    reals = {"SUT1": A.load_real("sut1dump"), "SUT2": A.load_real("sut2")}
    pts = {"OP*": (16, None), "OP_c": (24, None)}
    res = dict(meta=dict(doc=__doc__.strip(), post_hoc=True), accept={}, reverse={}, null_tost={}, bounds={})
    for sut in ("SUT1", "SUT2"):
        RH = pc.real_hits_from_table(reals[sut])
        rows = pc.rows_from_tables(A.twin_table(sut), RH, 3, cat)
        rn = pc.rows_from_tables(A.null_table(sut), RH, 1, cat)
        res["accept"][sut], res["reverse"][sut], res["null_tost"][sut] = {}, {}, {}
        for n, (K, h) in pts.items():
            ev = A.ev_frame(rows, K, h, 2)
            res["accept"][sut][n] = accept_lists(ev)
            rev = (ev.q_w > 0) & (ev.p_w == 0)
            res["reverse"][sut][n] = dict(num=int(rev.sum()), den=len(ev), forward=int(ev.D_w.sum()))
            res["null_tost"][sut][n] = tost(A.ev_frame(rn, K, h, 1))
    res["bounds"] = {f"J{j}": dict(delta=float(ucp(j, 48, A.DELTA)), delta_half=float(ucp(j, 48, A.DELTA / 2))) for j in range(5)}
    dump(res, "p6_r2_addenda.json")
    for sut in res["accept"]:
        for n in pts:
            a = res["accept"][sut][n]
            print(sut, n, "J", a["J"], "loso acc/fa/disc", a["loso"]["accepted"], a["loso"]["false_accept"], a["loso"]["accepted_discordant"],
                  "| full acc/fa", a["full"]["accepted"], a["full"]["false_accept"], "| reverse", res["reverse"][sut][n],
                  "| tost", [round(x * 100, 2) for x in res["null_tost"][sut][n]["ci90_union"]], res["null_tost"][sut][n]["equivalent"])
    print(res["bounds"])


if __name__ == "__main__":
    main()
