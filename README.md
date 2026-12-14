# No Free Credit — research artifact

Artifact for the manuscript *"No Free Credit: Simulation-Based Tests Cannot Shorten Zero-Failure Acceptance of
Deep-Learning Perception Without a Measured Sim-to-Real Link"* (Dat Lam Quoc), prepared for IEEE Transactions on
Software Engineering: `manuscript/main_tse.tex`, `manuscript/supplement_tse.tex` (build: `bash manuscript/build_tse.sh`).
Repository: https://github.com/lamquocdat01/no-free-credit-artifact · release tag `tse-v1.0`.
Manuscript as submitted: tag `tse-v1.2`; data and code unchanged since `tse-v1.0` (v1.2 changes only the AI-use statement).
The extension E5–E7 (second system under test, challenged operating point, null-twin) was fixed in an analysis plan at
tag `prereg-17-p6` (`prereg/PREREG_17_P6.md`, SHA-256 `e56a1cc07dca60d6e51950a4b35c6a498093b277923f51eb8cd60b09b5a34626`)
before any of its detector runs. The numbers of the base study are those of commit 890465bd9267.

The artifact reproduces every number, table and figure of the manuscript from the result tables in `data/results/`.
The detectors are **frozen — no training is performed anywhere in this study**; all results come from fixed pre-trained
detectors applied to public video benchmarks and to synthetic twins of their events.

## Layout

| Path | Content | Licence |
|---|---|---|
| `code/` | analysis pipeline: corpus rebuild, per-frame hit tables, twin construction, discordance, certificates, audits (`e0_checks.py`, `m3_validity_audit.py`, `m4_exchange_rate.py`, `c2_c5a_empirical.py`, `w0_*.py`, `w2_event_definition.py`, …) | MIT (`LICENSE-CODE`) |
| `tools/` | number/table/figure generators and checkers: `make_numbers.py`, `check_numbers.py`, `make_main_tables.py`, `make_supp_tables.py`, `make_figs.py`, `make_proofs_numbers.py`, `check_front_ress.py`, `check_front_simpat.py` | MIT |
| `data/results/` | result tables used by the manuscript (JSON, CSV, Parquet): event manifests, per-frame hit tables, twin outcomes, certificates, audits | CC BY 4.0 (`LICENSE-DATA`) |
| `data/numbers.tex`, `data/proofs_numbers.tex` | every number printed in the manuscript, one macro each, generated from `data/results/` | CC BY 4.0 |
| `data/sprites/person/` | synthetic person sprites generated with MPFB 2 from its CC0 assets | CC0 (as generated) |
| `figs/` | figures of the manuscript | CC BY 4.0 |
| `manuscript/` | LaTeX sources and PDFs of the manuscript and supplement (added after the data tag); build with `pdflatex` + `bibtex` from `manuscript/` | CC BY 4.0 |

## Reproduce the numbers, tables and figures (no detector, minutes on a laptop)

Python 3.11 with `numpy`, `pandas`, `pyarrow`, `scipy`, `matplotlib`, `opencv-python`:

```bash
python tools/make_numbers.py        # -> manuscript/numbers.tex (one macro per number, source + numerator/denominator)
python tools/check_numbers.py       # regenerates and compares with the committed numbers; 45 independent re-derivations; exit 0
python tools/make_main_tables.py    # -> manuscript/tab_*.tex (grid, must-fail, event definition, C4b, confusion, fidelity, LOSO)
python tools/make_supp_tables.py    # -> manuscript/supp_tables.tex (supplementary tables S1-S16; also manuscript/supp_refs.tex)
python tools/make_figs.py           # -> manuscript/figs/fig_tiers, fig_leak, fig_loso, fig_sprites
python code/w0_exchange_rate_v2.py  # -> figs/fig_exchange_rate (and data/results/exchange_rate_v2.json)
python code/f1_worst_phase_site.py  # -> data/results/worst_phase.json, site_bound.json (worst-phase and site checks)
python tools/make_v10_compare.py    # -> data/results/v10_v11_compare.json (Table S16; needs the tags, i.e. a git clone)
```

| Manuscript item | Source file(s) in `data/results/` | Generator |
|---|---|---|
| Table 3 (Result 2 credits and two-tier plan) | `c2_mc.json`, `c2_empirical.json` | `make_numbers.py` |
| Result 3–4 numbers, Table 4 (per-camera requirement) | `c3_numbers.json`, `c4_power.json`, `validity_audit.json` | `make_numbers.py`, `make_main_tables.py` |
| Certificates by tier (table + figure) | `e0_units.json` | `make_numbers.py`, `make_figs.py` |
| Exchange rate (table, grid, figure) | `exchange_rate.json`, `exchange_rate_v2.json` | `make_main_tables.py`, `w0_exchange_rate_v2.py` |
| Real vs twin outcomes, LOSO, must-fail | `e0_confusion.json`, `validity_audit.json`, `must_fail_v2.json` | `make_main_tables.py`, `make_figs.py` |
| Event-definition sensitivity | `sens_event_definition.json` | `make_main_tables.py` |
| Tier table and exchange table, worst-phase columns/rows; Tables S12–S14 | `worst_phase.json` (from `code/f1_worst_phase_site.py`) | `make_numbers.py`, `make_supp_tables.py` |
| Site-level population bound (Section 6, Table S15) | `site_bound.json` (from `code/f1_worst_phase_site.py`) | `make_numbers.py`, `make_supp_tables.py` |
| Static domain in the three versions, 78 / 76 / 48 scenes (Section 5, Table S16) | `v10_v11_compare.json` (from `tools/make_v10_compare.py`; checks the earlier numbers against commits b60195a56383 and 22da0795de09) | `make_supp_tables.py` |
| Twin fidelity | `e0_geometry_sensitivity.json`, `twin_discordance_c0_main.json` | `make_main_tables.py` |
| Supplementary tables | all of the above + `e0_event_waterfall.json`, `iw_ablation_v2.json`, `c5a_monotone.json` | `make_supp_tables.py` |

## Pre-registered extension E5–E7 (TSE version)

| Path | Content |
|---|---|
| `prereg/PREREG_17_P6.md`, `prereg/PREREG_17_P6.sha256` | pre-registration (grid, selection rule for the challenged point, null-twin PASS criterion, reversal rule) |
| `data/results/p6_sut_registry.json` | the two systems under test: SUT1 `yolo26s-seg.pt` (SHA-256 `3da1d83e…37a4`), SUT2 `yolo26n-seg.pt` (SHA-256 `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`, 6,719,965 bytes, Ultralytics assets release v8.4.0) |
| `code/p6/` | `p6_real.py` (field side per SUT), `p6_null.py` (null-twin, both SUTs), `p6_analyse.py` (E5–E7), `p6_common.py` |
| `data/results/p6/real_sut2/`, `real_sut1dump/`, `null/`, `data/results/twin_p6_sut2/` | per-scene per-frame hit tables |
| `data/results/p6_e5_e7.json` | every E5–E7 number (grid, OP*, OP_c, exchange rates, null-twin, reversal check) |
| `tools/make_numbers_p6.py` | `manuscript/numbers_p6.tex` and tables `tab_p6_*.tex` from `p6_e5_e7.json` (`--check` compares) |
| `tools/check_numbers.py`, `tools/check_front_tse.py`, `tools/verify_refs.py` | number, front-matter and reference checks for the TSE version |

```bash
python code/p6/p6_analyse.py          # -> data/results/p6_e5_e7.json (minutes; B = 1000 bootstrap, 5 x 100,000 MC)
python tools/make_numbers_p6.py --check
```

Re-running the detector side (hours): `python tools/p6_run.py real_sut2 twin_sut2 null` (3 workers, RAM watchdog;
SUT selected by the environment variable `P17_SUT`, checked by `code/detector_guard.py` against the registry).

## Re-running the pipeline from raw data (optional, hours)

The raw inputs are **not redistributed**: CDnet 2014, LASIESTA and BMC frames and ground truth (obtain them from their
publishers), the per-frame detection dumps, the detector weights, and the Virtual KITTI 2 vehicle sprites
(CC BY-NC-SA 3.0; cut them with `code/twin/vkitti_sprites.py` from your own copy of Virtual KITTI 2).
Set `THS_DATASETS` to the folder that holds the datasets (default `./datasets`).

* **Detector:** `yolo26s-seg.pt` (Ultralytics), SHA-256 `3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4`,
  23,467,933 bytes; loaded only through `code/detector_guard.py`, which refuses any other weights. Settings: confidence
  0.25, IoU 0.7, input 640 px, CPU.
* **Detection dumps:** one JSON per video, `{"frames": [{"frame": i, "boxes": [[x1,y1,x2,y2,score,cls], ...]}]}`, produced
  with the detector and settings above on every frame, frames in text-sorted file order (the per-dataset map to the true
  frame number is in `code/gstar_common.py`). The dumps were produced by a separate batch run and are not part of this
  artifact; their SHA-256 tree hashes (per dataset) are listed in `data/results/corpus17_manifest.json`
  (`raw_detection_dumps`), together with the hashes of the raw ground-truth trees.
* **Corpus:** `python code/corpus17.py` rebuilds the event corpus from the dumps and ground truth.
* **Twins:** `python code/twin/build_twin.py full` (per scene, resumable). **Resource rule:** at most 3 workers; start only
  with at least 4 GB of free RAM and stop the run if free RAM stays below 2 GB. Building the twins of the 78 scenes of the C0 run (48 static, 26 camera-jitter and
  4 moving-camera scenes) took about 18 CPU-hours on a laptop CPU.
* **Analyses:** `code/e0_checks.py`, `code/m3_validity_audit.py`, `code/m4_exchange_rate.py`, `code/c2_c5a_empirical.py`,
  `code/w0_must_fail_v2.py`, `code/w0_exchange_rate_v2.py`, `code/w2_event_definition.py`, `code/f1_worst_phase_site.py`
  (seed 42 everywhere).

## Citation

See `CITATION.cff`. Release: tag `tse-v1.0` (record: `data/results/repo_release_tse.json`).
Note: at the tag, `tools/check_numbers.py` stops because `data/results/repo_release.json` (release record of the base
study, read by `tools/make_numbers.py`) had been overwritten; the next commit on `main` restores it. The PDFs rebuild
from the tag with identical text. Use `main` to run the number check.

## Versions

* `tse-v1.0` (2026-12-12) — IEEE TSE version: base study (48-scene static domain) plus the extension E5–E7 fixed at
  tag `prereg-17-p6`.
* Version history: earlier internal drafts are commits b60195a56383 (78-scene domain), 22da0795de09 (76 scenes) and
  890465bd9267 (48 scenes, the numbers used here); `manuscript/main_ress.tex` and `main_simpat.tex` are earlier
  formatted versions of the same study, kept for reference.
