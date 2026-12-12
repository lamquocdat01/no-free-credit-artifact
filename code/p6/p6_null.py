"""P6 E7 null-twin (PREREG section 5): the C0 twin path with the sprite replaced by the real object's own pixels.

Per foreground frame t of every a256 event of the 48 main scenes:
  base = real frame with the dilated GT object (+ shadow) mask replaced by the plate   (exactly build_twin.scene_job)
  null = base with the real pixels inside the UNDILATED GT object mask pasted back     (CDnet label 255; LASIESTA non-black)
  GT of the null frame = the real GT labels; both SUTs run on the same null frame (one deterministic variant).
Exact early stop as C0: once BOTH SUTs' null hits of an event cover all 48 residues mod 48, its remaining frames are skipped.
Output (per scene, resumable): results/p6/null/frames_<ds>__<video>.parquet (columns twin_hit_SUT1, twin_hit_SUT2, ...)
Usage: python p6_null.py [--workers 3] [--only v1,v2]
"""
from __future__ import annotations

import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p6_common as pc  # noqa: E402

LCM = 48


def scene_job(args):
    ds, cat, v, out_dir, threads = args
    out_p = Path(out_dir) / f"frames_{ds}__{v}.parquet"
    if out_p.exists():
        return str(out_p), "cached"
    import cv2
    import numpy as np
    import torch
    torch.set_num_threads(threads)
    import detector_guard as dg
    from build_twin import frame_path, gt_remove_mask, make_plate
    from gstar_common import eval_frame
    models = {}
    for s in ("SUT1", "SUT2"):
        os.environ["P17_SUT"] = s
        models[s] = dg.load_detector()
    os.environ["P17_SUT"] = "SUT1"
    F = pc.scene_frames(ds, v)
    if cat is None and "category" in F:
        cat = F.category.iloc[0]
    plate, pinfo, _ = make_plate(ds, cat, v, F)
    Fi = F.set_index("frame")
    E = pc.events(ds, v)
    rows, t0 = [], time.time()
    for e in E.itertuples():
        seg = pc.event_fg_frames(Fi, e)
        cov = {s: set() for s in models}
        for t in seg.index.values:
            if all(len(c) == LCM for c in cov.values()):
                break
            t = int(t)
            real = cv2.imread(str(frame_path(ds, cat, v, t)))
            rm = gt_remove_mask(ds, cat, v, t, real.shape)
            lab, n, obj = pc.gt_labels(ds, cat, v, t)
            null = real.copy()
            null[rm] = plate[rm]
            null[obj] = real[obj]
            r = dict(dataset=ds, category=cat, video=v, event_id=int(e.event_id), variant=0, frame=t,
                     ring_px=int((rm & ~obj).sum()), obj_px=int(obj.sum()), plate_source=pinfo["plate_source"])
            for s, m in models.items():
                ev = eval_frame(lab, n, pc.boxes_of(m.predict(null, **dg.PREDICT_KW)[0]))
                r[f"twin_hit_{s}"] = bool(ev["hit"])
                r[f"twin_score_{s}"] = float(ev["score"])
                if ev["hit"]:
                    cov[s].add(t % LCM)
            rows.append(r)
    df = pd.DataFrame(rows)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)
    return str(out_p), f"{len(df)} rows {time.time() - t0:.0f}s plate={pinfo['plate_source']}"


def main():
    a = sys.argv
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 3
    scenes = pc.main_scenes()
    if "--only" in a:
        keep = set(a[a.index("--only") + 1].split(","))
        scenes = [s for s in scenes if s[2] in keep]
    out = pc.P6 / "null"
    out.mkdir(parents=True, exist_ok=True)
    print("scenes", len(scenes), flush=True)
    thr = max(1, (os.cpu_count() or 8) // workers)
    with get_context("spawn").Pool(workers) as pool:
        for p, msg in pool.imap_unordered(scene_job, [(ds, cat, v, str(out), thr) for ds, cat, v in scenes]):
            print(p, msg, flush=True)


if __name__ == "__main__":
    main()
