"""P6 E5 real side: A1 (G*) hit flag on EVERY foreground frame of every a256 event of the 48 main scenes.

--source dump : SUT1 boxes from the v1.2 detection dumps (validation: must reproduce the v1.2 hit flags, PREREG 3.1)
--source live : the detector selected by P17_SUT (detector_guard), run on the real frame (BGR, as the dumps)
Output (per scene, resumable): results/p6/real_<name>/frames_<ds>__<video>.parquet
Usage: python p6_real.py --source dump|live --name NAME [--workers 3] [--pilot 5]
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


def scene_job(args):
    ds, cat, v, source, out_dir, threads = args
    out_p = Path(out_dir) / f"frames_{ds}__{v}.parquet"
    if out_p.exists():
        return str(out_p), "cached"
    import cv2
    from build_twin import frame_path
    from gstar_common import eval_frame, lasiesta_order, load_dets
    F = pc.scene_frames(ds, v)
    if cat is None and "category" in F:
        cat = F.category.iloc[0]
    Fi = F.set_index("frame")
    E = pc.events(ds, v)
    model = None
    if source == "live":
        import torch
        torch.set_num_threads(threads)
        from detector_guard import PREDICT_KW, load_detector
        model = load_detector()
    else:
        if ds == "CDnet2014":
            dets, num2idx = load_dets("CDnet2014", f"{cat}__{v}.json"), None
        else:
            from a4_gstar_ext import las_json
            dets = load_dets("LASIESTA", las_json(v))
            num2idx = {n: i for i, n in enumerate(lasiesta_order(v))}
    rows, t0, cache = [], time.time(), {}
    for e in E.itertuples():
        seg = pc.event_fg_frames(Fi, e)
        for t in seg.index.values:
            t = int(t)
            if t not in cache:
                lab, n, _ = pc.gt_labels(ds, cat, v, t)
                if model is not None:
                    img = cv2.imread(str(frame_path(ds, cat, v, t)))
                    boxes = pc.boxes_of(model.predict(img, **PREDICT_KW)[0])
                else:
                    boxes = (dets.get(t - 1) if ds == "CDnet2014" else dets.get(num2idx[t])) or []
                ev = eval_frame(lab, n, boxes)
                cache[t] = (bool(ev["hit"]), float(ev["score"]), len(boxes))
            h, s, nb = cache[t]
            rows.append(dict(dataset=ds, category=cat, video=v, event_id=int(e.event_id), frame=t, real_hit=h,
                             real_score=s, n_boxes=nb, v12_hit=bool(seg.loc[t, "hit"]) if pd.notna(seg.loc[t, "hit"]) else False))
    df = pd.DataFrame(rows)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_p, index=False)
    return str(out_p), f"{len(df)} rows {len(cache)} frames {time.time() - t0:.0f}s"


def main():
    a = sys.argv
    source = a[a.index("--source") + 1]
    name = a[a.index("--name") + 1]
    workers = int(a[a.index("--workers") + 1]) if "--workers" in a else 3
    scenes = pc.main_scenes()
    if "--pilot" in a:
        n = int(a[a.index("--pilot") + 1])
        E = pc.events()
        ok = set(E[E.duration >= pc.D_MIN].video)
        scenes = [s for s in scenes if s[2] in ok][:n]
    out = pc.P6 / f"real_{name}"
    out.mkdir(parents=True, exist_ok=True)
    print("scenes", len(scenes), "source", source, "SUT", os.environ.get("P17_SUT", "SUT1"), flush=True)
    thr = max(1, (os.cpu_count() or 8) // workers)
    jobs = [(ds, cat, v, source, str(out), thr) for ds, cat, v in scenes]
    with get_context("spawn").Pool(workers) as pool:
        for p, msg in pool.imap_unordered(scene_job, jobs):
            print(p, msg, flush=True)


if __name__ == "__main__":
    main()
