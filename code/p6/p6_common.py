"""P6 shared helpers (12-12-2026): scene/event lists, GT labels, per-frame real/null evaluation, event rows per SUT.

Everything here reuses the v1.2 definitions (gstar_common.eval_frame, build_twin.make_plate / gt_remove_mask,
e0_checks.event_rows layout) so that SUT1 numbers recomputed through this path equal the v1.2 numbers (checked).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "twin"))
from common import RESULTS  # noqa: E402
from gstar_common import CDNET_ROOT, LAS_ROOT, label_binary, label_colours  # noqa: E402

P6 = RESULTS / "p6"
P6.mkdir(parents=True, exist_ok=True)
KS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 48]
GRID = [(16, None), (24, None), (16, 96), (24, 96), (16, 64), (24, 64), (16, 48), (24, 48)]   # PREREG section 4
D_MIN, EPS = 32, 0.20


def main_scenes():
    bg = json.load(open(RESULTS / "p1_background17.json", encoding="utf-8"))
    keep = set(bg["by_tier"]["main"])
    out = [(r["dataset"], r["category"] if r["dataset"] == "CDnet2014" else None, r["video"]) for r in bg["scenes"]
           if r["video"] in keep]
    return sorted(out, key=lambda s: (s[0], s[2]))


def events(ds=None, v=None):
    E = pd.read_csv(RESULTS / "miss_matrix_Gstar_a256.csv")
    E = E[E.def_a256]
    if ds is not None:
        E = E[(E.dataset == ds) & (E.video == v)]
    return E


def scene_frames(ds, v):
    F = pd.read_parquet(RESULTS / f"gstar_frames_{ds}.parquet")
    return F[F.video == v].sort_values("frame").reset_index(drop=True)


def event_fg_frames(Fi, e):
    fr = [t for t in range(int(e.onset_frame), int(e.onset_frame) + int(e.duration)) if t in Fi.index]
    seg = Fi.loc[fr]
    return seg[seg.has_fg.astype(bool)]


def gt_labels(ds, cat, v, t):
    """Same GT labelling as build_twin.real_eval (v1.2)."""
    if ds == "CDnet2014":
        g = cv2.imread(str(CDNET_ROOT / cat / v / "groundtruth" / f"gt{t:06d}.png"), cv2.IMREAD_GRAYSCALE)
        if g.ndim == 3:            # ultralytics patches cv2.imread: grayscale comes back as (H, W, 1) once it is imported
            g = g[:, :, 0]
        lab, n = label_binary(g == 255)
        obj = g == 255
    else:
        rgb = cv2.imread(str(LAS_ROOT / f"{v}-GT" / f"{v}-GT_{t}.png"))[:, :, ::-1]
        lab, n, _ = label_colours(rgb)
        obj = rgb.max(axis=2) > 20
    return lab, n, obj


def boxes_of(res):
    if res.boxes is None or not len(res.boxes):
        return []
    d = res.boxes.data.cpu().numpy()
    return [[int(b[0]), int(b[1]), int(b[2]), int(b[3]), round(float(b[4]), 4), int(b[5])] for b in d]


def event_heights():
    """Median GT box height (largest object, foreground frames) per a256 main event -> {(ds, video, event_id): h}."""
    out = {}
    E = events()
    for ds in E.dataset.unique():
        F = pd.read_parquet(RESULTS / f"gstar_frames_{ds}.parquet", columns=["video", "frame", "has_fg", "L_bbox"])
        F = F[F.has_fg.astype(bool)].dropna()
        byv = {v: g.set_index("frame").L_bbox for v, g in F.groupby("video")}
        for e in E[E.dataset == ds].itertuples():
            if e.video not in byv:
                continue
            s = byv[e.video]
            fr = [t for t in range(int(e.onset_frame), int(e.onset_frame) + int(e.duration)) if t in s.index]
            b = np.array([list(map(int, s[t].split(","))) for t in fr])
            out[(ds, e.video, int(e.event_id))] = float(np.median(b[:, 3] - b[:, 1]))
    return out


def rows_from_tables(T, RH, n_var, category):
    """Event rows in the e0_checks.event_rows layout.
    T: twin per-frame rows (dataset, video, event_id, variant, frame, twin_hit); RH: {(ds, v, eid): array of real hit frames};
    n_var: number of twin variants (3 for sprite twins, 1 for the null-twin)."""
    E = events()
    E = E[E.video.isin(T.video.unique())]
    H = event_heights()
    rows = []
    for (ds, v, eid), g in T.groupby(["dataset", "video", "event_id"]):
        e = E[(E.dataset == ds) & (E.video == v) & (E.event_id == eid)].iloc[0]
        fr_all = np.arange(int(e.onset_frame), int(e.onset_frame) + int(e.duration))
        rr = RH[(ds, v, int(eid))]
        r = dict(dataset=ds, category=category.get(v, "LASIESTA"), video=v, event_id=int(eid), duration=int(e.duration),
                 h_med=H[(ds, v, int(eid))], n_var=n_var, tier="main")
        for K in KS:
            cov = np.zeros(K, bool)
            cov[np.unique(fr_all % K)] = True
            rh = np.zeros(K, bool)
            rh[np.unique(rr % K)] = True
            th = np.zeros((n_var, K), bool)
            for vi, gv in g.groupby("variant"):
                th[int(vi), np.unique(gv.frame.values[gv.twin_hit.values.astype(bool)] % K)] = True
            r[f"cov{K}"], r[f"rh{K}"], r[f"th{K}"] = cov, rh, th
            # lemma C3 per event x phase: real miss <= twin miss + (real miss & twin catch)
            rule = 2 if n_var == 3 else 1
            rm, tc = ~rh, th.sum(0) >= rule
            assert np.all(rm.astype(int) <= (~tc).astype(int) + (rm & tc).astype(int)), "C3 cell violated"
        rows.append(r)
    return rows


def real_hits_from_table(R):
    """R: per-frame real table (dataset, video, event_id, frame, real_hit) -> {(ds, v, eid): hit frames}."""
    out = {}
    for (ds, v, eid), g in R.groupby(["dataset", "video", "event_id"]):
        out[(ds, v, int(eid))] = np.sort(g.frame.values[g.real_hit.values.astype(bool)]).astype(int)
    return out


def load_dir(d):
    ps = sorted(Path(d).glob("frames_*.parquet"))
    return pd.concat([pd.read_parquet(p) for p in ps], ignore_index=True) if ps else pd.DataFrame()
