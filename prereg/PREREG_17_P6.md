# PREREG_17_P6 — pre-registration of the added experiments E5–E7 (topic 17, P6, IEEE TSE rewrite)

Written 12-12-2026, **before** any run of the second system under test (SUT2), before the null-twin is built and before the
pilot. Hashed (SHA-256, `prereg/PREREG_17_P6.sha256`) and tagged `prereg-17-p6` in the artifact repository. After the tag
this file is not edited; any deviation is written as a dated, hashed Amendment (`prereg/AMENDMENT_17_P6_<n>.md`) **before**
the affected run is repeated.

## 0. What is fixed and what is new
- Fixed (not re-run, not re-tuned): all v1.2 data and numbers (tag `ress-v1.2` = 890465bd9267): event corpus, Mode G* hit rule
  (A1: cover ≥ 0.5 or IoU ≥ 0.3 against the largest GT object, any COCO class), event definition a256 (largest object
  ≥ 256 px, maximal runs, gap 1), the 48 static main-domain scenes (`results/p1_background17.json`, tier `main`), the twin
  construction C0 (`code/twin/build_twin.py`, `--select aspect --profile none`, 3 sprite variants with seeds 42/43/44,
  plate, placement, shading, shadow; exact early stop at 48 residues), the majority rule (twin "catches" at a phase when ≥ 2
  of the 3 sprite variants catch), the operating point OP* = (ε = 0.20, d_min = 32 frames, K = 16), δ = 0.05.
- Known before writing this file (stated for transparency): every v1.2 number of SUT1, including the per-event real and
  twin outcomes at all K. The E6 grid below was chosen with that knowledge, but without any SUT2 or null-twin output.
- New: SUT2 (E5), a pre-registered challenged operating point (E6), the null-twin (E7).

## 1. Systems under test
| | model | file (folder 17) | SHA-256 |
|---|---|---|---|
| SUT1 | yolo26s-seg (v1.2 detector) | `assets/models/yolo26s-seg.pt` | 3da1d83e…a7c197837a4 |
| SUT2 | yolo26n-seg (same family, smaller) | `assets/models/yolo26n-seg.pt` | 361fbfab…b71e73f |

Both are the official Ultralytics assets release v8.4.0 files (SUT1 re-downloaded 12-12-2026: identical hash). Same
settings for both: conf 0.25, IoU 0.7, input 640 px, CPU, frames in BGR as read by OpenCV. Loaded only through
`code/detector_guard.py` (environment variable `P17_SUT`); no fallback. Frozen: no training, no threshold tuning.

## 2. Units and quantities (unchanged definitions)
Unit = event. For event e and period K, sampling phase φ ∈ {0..K−1}: real miss rm_e(φ) = no real G* hit on frames ≡ φ (mod K)
inside the event; twin catch tc_e(φ) = majority of variants hit at a frame ≡ φ. Per event and phase the lemma C3 cell
inequality rm ≤ (1 − tc) + rm·tc holds by construction and is asserted in code.
- **Primary (integer, worst phase)**: p_w = share of events missed at ≥ 1 phase; q_w = share of events whose twin misses at
  ≥ 1 phase; D_w = number of events discordant (real miss & twin catch) at ≥ 1 phase; J = scenes with ≥ 1 discordant event;
  U_fleet = U_CP(D_w, N), U_pop = U_CP(J, m) (one-sided Clopper–Pearson at δ).
- **Sensitivity (expected form)**: the same quantities averaged over a uniform random phase (v1.2 `m3_validity_audit.event_table`).
- **n_cam** = n_direct(p̂, ε): smallest real-event count whose one-sided CP bound certifies p ≤ ε with power 0.80 at p = p̂
  (`a2_operating_points.n_required`); "not certifiable" if p̂ ≥ ε.
- **Saving (C3/C4 twin route)**: v1.2 rule, unchanged: camera s is accepted by the twin with zero real events iff
  q_s + U_CP(J_−s, m − 1; δ/2) ≤ ε, with q_s either known (q_known) or the finite-twin upper bound of the twin as built
  (q_finite); saving_s = n_direct − n_real (0 when the route fails). Reported: cameras saving (of m), median and IQR of
  saving per camera, false acceptances (accepted while p_w,s > ε) (`code/m4_exchange_rate.point`,
  `code/w0_exchange_rate_v2.summarise`, `code/f1_worst_phase_site.exchange`).
- Scene bootstrap B = 1000 (resampling scenes with their events), 5 seeds 42–46, reported as the range over seeds.

## 3. E5 — second SUT
Population: the 161 a256 events of the 48 main scenes; OP* uses the 114 with duration ≥ 32.
1. Real side: SUT2 run on **every** foreground frame inside every such event (the real side has no early stop), A1 rule
   against the same GT labels as v1.2. Validation step (must pass before any SUT2 number is used): the same code fed with the
   v1.2 SUT1 detection dumps reproduces the v1.2 real hit flags on all these frames (0 mismatches); if not → stop and amend.
2. Twin side: the C0 twins rebuilt with SUT2 (same scenes, same seeds, same sprites; only the detector differs), tag `p6_sut2`.
3. Output per SUT × OP (OP* and OP_c of E6): p_w, q_w, D_w, U_fleet, J, U_pop, n_cam, saving (q_known, q_finite),
   false acceptances; expected-form sensitivity; scene-bootstrap CI of p_w and q_w.

## 4. E6 — challenged operating point (grid and selection rule fixed here)
Grid, d_min = 32, ε = 0.20 fixed; cells in this order (closest to OP* first):
(K, h_max) = (16, ∞) [= OP*], (24, ∞), (16, 96), (24, 96), (16, 64), (24, 64), (16, 48), (24, 48),
where h_max restricts the events to those whose median GT box height (largest object, over the event's foreground frames)
is ≤ h_max pixels. K ∈ {16, 24} keeps K ≤ d_min (no structurally empty phase) and divides 48 (exact under the twin's early
stop).
- **Selection rule:** OP_c = the first cell in this order with N ≥ 30 events and worst-phase real miss p_w > 0.05 for at
  least one SUT. If no cell qualifies, there is no challenged point: reported verbatim as a result, no further search.
- Every cell of the grid is reported for both SUTs (N, m, p_w, q_w, D_w, J, U_pop, n_cam, cameras saving), qualifying or not.
- OP* itself is always reported. If OP_c = OP*, it is reported once.

## 5. E7 — null-twin (validity check of the twin construction)
Construction (per event frame, same plate and same removal mask as C0): base = real frame with the dilated GT object mask
(+ shadow) replaced by the plate (exactly as C0); then the **real object's own pixels** inside the undilated GT object mask
(CDnet: label 255; LASIESTA: non-black label pixels) are pasted back. The null-twin GT = the real GT labels. No sprite, no
shading, one deterministic variant (no majority rule; the single run decides). The only differences from the real frame are
the 3-px ring around the object and the removed shadow, both filled with the plate. Run with SUT1 and SUT2, the same exact
early stop (once both SUTs cover the 48 residues the event's remaining frames are skipped).
- Quantities per SUT at OP* and at OP_c: D_null = mean over events of the share of phases where the real and the null-twin
  outcomes disagree (|rm − nm|, uniform phase); Δ = mean(nm) − mean(rm) (null-twin miss minus real miss, uniform phase), with
  a scene-bootstrap 95 % percentile CI (B = 1000, seeds 42–46: the widest interval over seeds is used).
- **PASS (per SUT) iff, at OP* and at OP_c, D_null ≤ 0.02 and the 95 % CI of Δ contains 0.** Otherwise FAIL.
- A FAIL is reported verbatim as a negative result on the twin construction (the background / plate path alone moves the
  outcome). The twin is not modified after seeing the numbers. Sensitivity (reported, not part of PASS): K = 1 over all 161
  events, and the worst-phase form.

## 6. Theorem checks
- C3 per event × phase × K × SUT: asserted in code (any violation stops the run).
- MC check of the C3 bound at the sampled phase, per SUT × OP: 100,000 draws of (event, phase) uniformly; count of draws with
  real miss = 1 and twin miss = 0 and not discordant must be 0. Seed 42 (5 seeds 42–46 for reporting).
- C1/C2 numbers (n0, exact price) are design quantities and do not change with the SUT.

## 7. When the main sentence of the paper would be reversed (hard gate 2 of the P6 FULLRUN prompt)
The v1.2 main sentence: at the pre-specified operating point, the twin as built replaces no field event for the median
camera. It is **reversed** if, for some SUT at OP* or OP_c, the twin as built (q_finite) saves real events for the median
camera (more than half of the m cameras save), or if any C3 check fails. Then the run stops after S1 and the text is not
rewritten. E7 FAIL is not a reversal.

## 8. Pilot (S0)
SUT2 real side only, 5 main scenes, OP*: the first 5 main scenes, sorted by (dataset, video), that contain at least one
OP* event. Purpose: timing (seconds per frame) and whether p̂ > 5 % is plausible at OP*.
Pilot numbers are not used in the paper except as a timing estimate. No other scene is run before the pilot report.

## 9. Resources
CLAUDE.md folder 17: ≤ 3 workers, start only with ≥ 4 GB free RAM, stop the process tree if free RAM stays < 2 GB
(3 consecutive polls, 20 s apart); one detector job at a time; seed 42; `ultralytics` imported only in subprocesses.
Runner: `tools/p6_run.py` (log `results/p6_run.log`).
