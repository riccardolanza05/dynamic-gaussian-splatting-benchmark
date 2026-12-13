# Results

The numbers of both studies, how to read them, and what they say. Protocols and definitions are in [METHODOLOGY.md](METHODOLOGY.md); every caveat referenced below is in [CAVEATS.md](CAVEATS.md). Every table and figure here is regenerated from the raw JSON in [`results/`](../results/README.md) by `scripts/analysis/run_all.sh`.

**How to read a run.** Each Protocol A run records roughly 30 evaluation checkpoints during training. *Final* is the last checkpoint at the end of the budget; *best* is the checkpoint with the highest test PSNR. Because each method/scene/protocol pair is trained once (single seed), differences of a few tenths of a dB on a single scene are within normal run-to-run variance.

## 1. Monocular study (D-NeRF)

Three methods, eight scenes, Tesla T4, 800×800, black background, 20 test views, LPIPS-VGG. 46 runs and 1 177 samples.

**Important context for the numbers below:**
* `lego` cannot be evaluated for 4DGS native-4D, and its Protocol A runs on `trex` and `jumpingjacks` stopped early (at 6 000 and 15 000 of 30 000 steps) because the T4 GPU ran out of time/memory.
* All cross-method averages therefore cover the **five scenes completed by all three methods** (`bouncingballs`, `hellwarrior`, `hook`, `mutant`, `standup`), using each run's **best** PSNR so that partial runs remain comparable.
* Batch sizes differ by design: 4DGS native-4D processes 1 to 24 views per step depending on the scene, whereas Deformable-3DGS and 4DGaussians always use 1 view per step.

### Protocol A: 30 000 steps each

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | step of best PSNR | PSNR lost best→end | training time | s per 1 000 steps | peak VRAM | Gaussians at the end |
|---|---|---|---|---|---|---|---|---|---|
| Deformable-3DGS | **40.76** | **0.991** | **0.014** | 28 800 | 0.01 | 36.7 min | 73 | 3 331 MB | 49 553 |
| 4DGaussians | 37.81 | 0.983 | 0.027 | 28 400 ¹ | 0.01 | **18.8 min** | **38** | **1 639 MB** | **40 184** |
| 4DGS native-4D | 34.92 | 0.974 | 0.035 | **10 400** | 0.62 | 113 min | 226 | 2 268 MB | 259 236 |

¹ Total steps, the 3 000 coarse steps included (25 400 in the fine stage alone, the value in `runs_summary.csv` and the dashboard).

* **Deformable-3DGS is the most accurate on all eight scenes** and on every metric, about 3 dB ahead of 4DGaussians, which is second everywhere (4DGS native-4D has a slightly lower LPIPS on `mutant` and `standup`).
* **4DGS native-4D peaks early and then degrades** (−0.62 dB on average, up to −2.14 dB on `jumpingjacks`) while its training loss keeps falling and its Gaussians multiply: it overfits in time. Each of its 4D primitives exists only for a stretch of time, and with a single camera that stretch is seen by very few images.
* `lego` is hard for everyone (about 25 dB) and the only scene where Deformable-3DGS and 4DGaussians tie.

![Post-peak degradation on D-NeRF](../results/dnerf/analysis/figures/27_peak_and_degradation.png)

### Protocol B: time to the same quality (first crossing)

| Method | steps | images seen | time | PSNR at the crossing | model on disk | Gaussians |
|---|---|---|---|---|---|---|
| 4DGS native-4D | **5 258** | 24 598 | 15.97 min | 34.44 | 70.0 MB | 103 237 |
| 4DGaussians | 8 315 | **8 315** | **3.49 min** | 33.99 | 17.9 MB | **22 697** |
| Deformable-3DGS | 8 302 | 8 302 | 6.71 min | 34.36 | **12.2 MB** | 40 918 |

The three land within 0.5 dB, as the protocol intends; the price differs. 4DGaussians is the fastest, about half the time of Deformable-3DGS and a fifth of 4DGS native-4D. **4DGS native-4D's lead in steps is an effect of its larger batches**: counted in images it uses three times as many as 4DGaussians, 4.6 times the time, and 3.9 times the disk (5.7 times Deformable-3DGS's).

![Wall-clock training time to reach the common per-scene L1 target on D-NeRF](../results/dnerf/analysis/figures/17_iso_loss_time_to_target.png)

### Equal budget, three definitions

Mean PSNR over the five common scenes, read *at* the budget (interpolated between samples, so not the *best* values above):

| Budget | 4DGaussians | 4DGS native-4D | Deformable-3DGS |
|---|---|---|---|
| 30 000 steps | 37.80 | 34.30 | **40.74** |
| 30 000 images seen | 37.80 | 34.37 | **40.74** |
| equal training time (the full run of the fastest method) | 37.80 | 34.08 | **38.36** |

Steps and images give the same ranking. Equal time shrinks Deformable-3DGS's lead from 2.9 to 0.6 dB, and 4DGaussians wins on `hook`, `mutant` and `jumpingjacks`. `hellwarrior`, where every method uses one view per step, is the control: the ranking is the same under all three.

![Winner under each definition of the budget](../results/dnerf/analysis/figures/44_winner_by_budget_definition.png)

### What the monocular study says

* **Best quality, if time is not the constraint: Deformable-3DGS**, on every scene and metric, at twice the training time of 4DGaussians and the highest VRAM.
* **Best quality for the cost: 4DGaussians**: second in quality, half the training time, the least VRAM, the fastest to the common target, first at equal time on three scenes. Its model has a fixed-size part (the HexPlane grid), so on simple scenes it can take more disk than Deformable-3DGS with fewer Gaussians.
* **4DGS native-4D** needs the fewest steps but the most time, disk and primitives, degrades after its peak, and cannot finish 30 000 steps on a T4 on its high-batch scenes. A single camera suits native 4D primitives poorly.
* **Time, not memory, was the constraint**: peak VRAM never passed 5.1 GB of the T4's 16 GB.

## 2. Multi-view study (N3DV)

Three methods, six scenes, all 300 frames, `cam00` held out (300 test views), 1352×1014, one NVIDIA L4. 18 Protocol A runs and 18 Protocol B runs.

**Important context for the numbers below** (full details in [CAVEATS.md](CAVEATS.md)):
* **Official budgets differ:** Protocol A runs each method for its own published iteration budget rather than a single shared step count.
* **Single-model Spacetime Gaussians:** we train one `ours_full` model across all 300 frames, whereas the original paper trains six separate 50-frame models; therefore the paper's headline PSNR is not directly comparable.
* **4DGS native-4D constraints:** we capped its primitive count at 2.66 M so it fits in 24 GB of VRAM, and two runs (`cook_spinach`, `sear_steak`) were resumed from checkpoints after an interruption. Because its paper reports the peak PSNR seen during training, compare the paper column against our **best** column.

### Protocol A: quality

PSNR (dB) on the 300 test views; step of the best sample in brackets.

| Scene | 4DGaussians final | best | paper | native-4D final | best | paper | Spacetime final | best |
|---|---|---|---|---|---|---|---|---|
| `coffee_martini` | 29.14 | 29.21 (12 000) | 27.34 | 28.19 | 28.22 (27 000) | 28.33 | 28.11 | 28.38 (14 000) |
| `cook_spinach` | 31.62 | 32.35 (4 000) | 32.46 | 32.14 | 33.08 (9 000) | 32.93 | 32.41 | 32.63 (22 000) |
| `cut_roasted_beef` | 32.32 | 32.74 (10 500) | 32.90 | 33.68 | 33.76 (15 000) | 33.85 | 32.35 | 32.73 (29 000) |
| `flame_salmon_1` | 29.62 | 29.68 (12 500) | 29.20 | 29.06 | 29.10 (22 000) | 29.38 | 28.47 | 28.58 (24 000) |
| `flame_steak` | 30.75 | 32.31 (8 500) | 32.51 | 29.93 | 32.83 (3 000) | 34.03 | 32.73 | 33.20 (15 000) |
| `sear_steak` | 32.33 | 33.53 (7 000) | 32.49 | 32.39 | 33.21 (6 000) | 33.51 | 33.27 | 33.68 (5 000) |
| **mean** | **30.96** | **31.64** | **31.15** | **30.90** | **31.70** | **32.01** | **31.22** | **31.53** |

Paper values come from arXiv 2310.08528 (`tab:dynerf_comparison`) for 4DGaussians and arXiv 2310.10642 (`tab:psnr_breakdown`) for 4DGS native-4D. Step counts for 4DGaussians refer to the fine stage (excluding the 3 000 coarse steps). For Spacetime Gaussians, evaluating each scene at the exact iteration listed in its official config yields a mean of 31.25 dB; the only published single-model 300-frame number in its paper (`flame_salmon` at 10 000 steps) is 29.17 dB, compared with 28.43 dB here.

| Mean, final sample | SSIM ↑ | LPIPS-AlexNet ↓ |
|---|---|---|
| 4DGaussians | 0.937 | 0.060 |
| 4DGS native-4D | 0.942 | 0.051 |
| Spacetime Gaussians | 0.943 | 0.053 |

* **Against the papers:** 4DGaussians finishes 0.19 dB below its paper's mean (while its best checkpoint exceeds it); 4DGS native-4D's best mean is 0.31 dB below its paper's, with five of the six scenes within 0.30 dB.
* **No clear winner on PSNR:** the three methods sit within 0.32 dB of each other at the end (0.17 dB at their best), and the top method changes from scene to scene. On perceptual metrics (SSIM and LPIPS), Spacetime Gaussians outperforms 4DGaussians on all six scenes.
* **Late-training instability in 4DGaussians and 4DGS native-4D:** neither method plateaus cleanly. On `flame_steak`, PSNR drops by 1.56 dB (4DGaussians) and 2.90 dB (4DGS native-4D) after an early peak because both drift in colour on the held-out camera while continuing to overfit the training cameras ([CAVEATS.md](CAVEATS.md#flame_steak-drifts-on-the-held-out-camera)). On its batch-2 scenes, 4DGaussians also fluctuates by 0.15–0.45 dB between consecutive checkpoints. By contrast, Spacetime Gaussians stays within 0.47 dB of its peak.
* **Scheduled opacity resets in Spacetime Gaussians:** its PSNR dips sharply to ~13 dB at steps 3 000 and 6 000 due to built-in opacity resets, then recovers by the very next evaluation checkpoint.

![Post-peak behaviour and opacity resets on N3DV](../results/n3dv/analysis/figures/27_peak_and_degradation.png)

### Protocol A: cost

| | 4DGaussians | 4DGS native-4D | Spacetime Gaussians |
|---|---|---|---|
| training time per scene | 49–50 min (batch 2), 106–111 min (batch 4); mean 69 | 404–483 min; mean 456 | 81–96 min; mean 86 |
| peak VRAM | 4.2–4.5 GB (batch 2), 11.2–12.7 GB (batch 4) | 12.3–19.6 GB | 5.0–5.5 GB |
| peak host RAM | 3.1–3.7 GB | 4.2–5.1 GB | 26–30 GB (it keeps the training images in RAM) |
| Gaussians at the end | 112 000–123 000 | 2.65–2.71 M | 329 000–518 000 |
| final model | 36–39 MB | 1 628–1 670 MB | 48–75 MB |

**4DGS native-4D trains about 6.6 times longer than 4DGaussians and 5.3 times longer than Spacetime Gaussians**, with models 22–46 times larger, for a best PSNR within 0.2 dB of theirs. Its official config densifies without limit until step 15 000, after which a step takes about 0.9 s; on four scenes its best sample comes within the first half of the budget.

### Protocol B: time to the same quality

Minutes of training to the first confirmed crossing of the common target (steps in brackets, 4DGaussians including its 3 000 coarse steps).

| Scene | 4DGaussians | 4DGS native-4D | Spacetime Gaussians | first |
|---|---|---|---|---|
| `coffee_martini` | 28.4 (5 973) | > 193.6 ¹ | **21.4** (7 204) | Spacetime |
| `cook_spinach` | **13.3** (6 217) | 17.4 (2 649) | 32.0 (11 750) ² | 4DGaussians |
| `cut_roasted_beef` | **9.5** (4 840) | 15.1 (2 372) | 9.7 (3 249) | 4DGaussians (by 0.2 min) |
| `flame_salmon_1` | 26.2 (5 620) | 163.6 (11 496) | **24.2** (7 666) | Spacetime |
| `flame_steak` | 7.2 (4 000) ³ | 14.5 (2 273) | **4.5** (1 364) | Spacetime |
| `sear_steak` | 11.6 (5 306) | 33.0 (4 250) | **4.5** (1 354) | Spacetime |

¹ Stopped at its credit ceiling after three isolated hits without two consecutive confirmations; reported as a lower bound.  
² First touched the target at 12.0 min, but a scheduled opacity reset pushed the error back above the threshold before it could be confirmed.  
³ Upper bound: the model had already crossed the target before Protocol B's minimum check at 1 000 fine steps.

| At the crossing | 4DGaussians | 4DGS native-4D | Spacetime Gaussians |
|---|---|---|---|
| model on disk | 28–33 MB | 476–1 654 MB | 52–107 MB |
| images seen | 8 000–23 892 | 9 092–45 984 | 2 708–23 500 |
| peak VRAM of the run | 3.5–12.0 GB | 7.7–14.6 GB | 4.7–5.0 GB |

* **Spacetime Gaussians reaches the target first on four scenes, 4DGaussians on two.**
* **4DGS native-4D is never first:** it takes 1.3× to >9× longer than the fastest method and finishes last on five of the six scenes. On `flame_salmon_1` and `coffee_martini`, its validation error hovers around the target for hours. On `cook_spinach`, `flame_steak` and `sear_steak`, it only crosses during its brief early peak — not at a quality level it sustains to the end ([CAVEATS.md](CAVEATS.md#protocol-b-measures-reaching-the-target-not-keeping-it)).
* **Why dedicated Protocol B runs were necessary:** estimating the crossing time from the Protocol A curves alone is off by a median of 33% on N3DV (versus 7% on D-NeRF). Because the validation curves are flat and noisy near the target, a fresh training run often crosses at a noticeably different time.

### Final comparison

![Final comparison, scene by scene](../results/n3dv/analysis/figures/45_final_scene_comparison.png)

| Wins over the six scenes | 4DGaussians | 4DGS native-4D | Spacetime Gaussians |
|---|---|---|---|
| Protocol A, best PSNR | 2 | 2 | 2 |
| Protocol A, final PSNR | 2 | 1 | 3 |
| Protocol A, final LPIPS-AlexNet | 0 | 2 | 4 |
| Protocol A, shortest training | 4 | 0 | 2 |
| Protocol A, smallest model | 6 | 0 | 0 |
| Protocol B, first to the target | 2 | 0 | 4 |
| Protocol B, smallest model at the target | 6 | 0 | 0 |

| Mean or median over the six scenes | 4DGaussians | 4DGS native-4D | Spacetime Gaussians |
|---|---|---|---|
| A: final / best PSNR (dB) | 30.96 / 31.64 | 30.90 / 31.70 | 31.22 / 31.53 |
| A: training (min, mean) | 69 | 456 | 86 |
| A: final model (MB, mean) | 38 | 1 648 | 56 |
| B: time to the target (min, median) | 12.5 | 25.2 ¹ | 15.5 |
| B: model at the target (MB, median) | 32 | 621 | 71 |

¹ Counting `coffee_martini` at its lower bound.

### What the multi-view study says

1. **Quality does not separate the three methods**: mean PSNR within 0.32 dB, each method best on two scenes; Spacetime Gaussians and 4DGS native-4D have the better LPIPS on most scenes.
2. **Cost separates them by an order of magnitude**: 4DGS native-4D trains 5–7 times longer and stores about 1.6 GB per scene, against 30–40 MB (4DGaussians) and 50–75 MB (Spacetime Gaussians).
3. **At equal quality Spacetime Gaussians and 4DGaussians are the fastest**, Spacetime Gaussians first on four scenes.
4. **4DGaussians has the smallest model on every scene in both protocols.**
5. **Always inspect the full training curve, not just the final score:** 4DGaussians and 4DGS native-4D can degrade after an early peak, while Spacetime Gaussians' scheduled opacity resets temporarily dip quality and can delay target confirmation.

## 3. What the two studies say together

* **4DGaussians is the cheapest method in both settings**: least or near-least training time, smallest or near-smallest model, fastest or near-fastest to a common quality.
* **4DGS native-4D is the most expensive in both**, in time and in model size, and in both it often peaks early: on D-NeRF it then loses 0.62 dB on average while its training error keeps falling; on N3DV its best sample comes within the first half of the budget on four scenes, followed by a strong colour drift on `flame_steak`.
* **Which method is most accurate depends on the setting.** With one camera Deformable-3DGS is clearly first (≈3 dB); with many cameras the three methods tested are within a few tenths of a dB, and cost decides.
* **The definition of "equal budget" matters**: equal steps, equal images and equal time can give different winners, so both studies report time and images seen next to steps.
* **Memory matters only in the multi-view setting**: under 5.1 GB on D-NeRF, but 4DGS native-4D's official N3DV config does not fit a 24 GB GPU on one scene, and Spacetime Gaussians needs about 26–30 GB of host RAM.

## 4. Figures and tables in the repository

Kept in the repository (the full set of 46 figures per study is regenerated by `scripts/analysis/run_all.sh`):

| Study | Figures (`results/<study>/analysis/figures/`) |
|---|---|
| D-NeRF (`dnerf`) | `08_psnr_vs_traintime`, `17_iso_loss_time_to_target`, `22_peak_vram_iters`, `27_peak_and_degradation`, `30_quality_vs_cost_scatter`, `31_aggregate_quality_dots`, `44_winner_by_budget_definition` |
| N3DV (`n3dv`) | `08_psnr_vs_traintime`, `10_psnr_vs_imagesseen`, `22_peak_vram_iters`, `27_peak_and_degradation`, `30_quality_vs_cost_scatter`, `31_aggregate_quality_dots`, `45_final_scene_comparison` |

Tables are in `results/<study>/analysis/tables/`: `runs_summary.csv` (one row per run; Protocol B first-crossing values in the `fc_*` columns), `curves_all.csv` (every sample), and the per-protocol tables; for N3DV also `table_official_readout.csv` (each run read at the step its authors read it) and `table_final_comparison.csv`. Each study also has an interactive dashboard, `results/<study>/analysis/benchmark_dashboard.html`.
