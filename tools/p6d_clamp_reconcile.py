"""P6d: reconcile the width-clamp share (frame_level.clamp_share) with the |aspect error| > 10% share of Table S9.
Read-only; same rows and rules as code/e0_checks.frame_level_geometry. Output results/p6d_clamp_reconcile.json."""
import json, pathlib
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parents[1] / "data" / "results"
T = pd.read_parquet(R / "gstar_frames_twin_c0_main.parquet")
T = T[T.def_a256].copy()
BW = {}
for ds in T.dataset.unique():
    F = pd.read_parquet(R / f"gstar_frames_{ds}.parquet", columns=["video", "frame", "L_bbox"]).dropna()
    for v, t, b in F.values:
        x = list(map(int, b.split(",")))
        BW[(v, int(t))] = max(2, x[2] - x[0])
W = np.array([BW[(v, int(t))] for v, t in T[["video", "frame"]].values])
clamp = np.abs(T.w_ratio.values * W - W) >= 0.1 * W - 0.5           # pixel rule used by the twin builder (0.5 px tolerance)
asp = np.abs(T.aspect_err.values) > 0.1                              # Table S9 bins
n = len(T)
out = dict(unit="twin frame rows (event x variant x frame), c0_main, def_a256", n_rows=n,
           clamp_pixel_rule=int(clamp.sum()), aspect_gt10=int(asp.sum()),
           clamp_and_aspect=int((clamp & asp).sum()), clamp_not_aspect=int((clamp & ~asp).sum()),
           aspect_not_clamp=int((~clamp & asp).sum()),
           median_box_width_px_clamp_not_aspect=float(np.median(W[clamp & ~asp])) if (clamp & ~asp).any() else None,
           median_box_width_px_all=float(np.median(W)))
json.dump(out, open(R / "p6d_clamp_reconcile.json", "w"), indent=1)
print(json.dumps(out, indent=1))
