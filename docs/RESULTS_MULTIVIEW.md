# Results: Protocols A and B on Neural 3D Video (multi-view)

Analysis of the 18 Protocol A runs of the multi-view study: three methods × the six N3DV scenes, all 300 frames, `cam00` held out (300 test views), 1352×1014, one NVIDIA L4 (24 GB) for every run. One run per method and scene, one seed. The protocol is in [METHODOLOGY_MULTIVIEW.md](METHODOLOGY_MULTIVIEW.md); what to be careful about is in [DISCLOSURES_MULTIVIEW.md](DISCLOSURES_MULTIVIEW.md). Protocol B (equal quality target) is in §5: 17 of its 18 runs reached a confirmed crossing; the eighteenth (4DGS native-4D, `coffee_martini`) had not confirmed one when it was stopped at its credit ceiling.

The raw data are the `benchmark/` folders under [`results/n3dv/`](../results/n3dv): for every run, the configuration (`benchmark_config.json`), the ~30 evaluation samples (`benchmark_iterations.json`), the per-sample memory series (`resource_series.json`) and the attempt log. Every table and figure below is regenerated from them by

```bash
cd results/analysis/scripts
GS_ROOT="$(pwd)/../../n3dv" GS_STUDY=n3dv ./run_all.sh
```

which writes `results/n3dv/analysis/` (tables, 46 figures, dashboard). Six figures are kept in the repository; the rest regenerate locally. The trained models, the per-sample snapshots and the rendered videos are too large for the repository and are kept outside it.

## 1. Caveats that must accompany these numbers

1. **Protocol A is not an equal-budget comparison.** Each method runs at its official N3DV budget: 4DGaussians 3 000 + 14 000 steps (34 000 or 68 000 images seen), 4DGS native-4D 30 000 steps at batch 4 (120 000 images), Spacetime Gaussians 30 000 steps at batch 2 (60 000 images). Compare on time or images seen, not on steps (DISCLOSURES §1).
2. **Spacetime Gaussians is one `ours_full` model on all 300 frames**, not the six 50-frame models of its paper (DISCLOSURES §2). Its numbers are comparable with the paper's on `flame_salmon_1` only.
3. **4DGS native-4D ran with a cap of 2 660 000 primitives** from `cook_spinach` on, because the official configuration does not fit 24 GB on that scene; two of its runs were resumed after an interruption (DISCLOSURES §10). Its VRAM peaks on the two resumed runs cover the resumed part only.
4. **Three readings of every run.** *Final* is the last sample. *Best* is the highest PSNR over the ~30 samples. *Official* is the step each method's own evaluation reads: the end of the run for 4DGaussians and 4DGS native-4D, the per-scene `test_iteration` of the configs for Spacetime Gaussians (25 000; 10 000 on `coffee_martini`, 12 000 on `flame_salmon_1`). 4DGS native-4D's paper reports the best PSNR during training (DISCLOSURES §11), so its *best* is the reading to set next to its paper.
5. **One run per configuration.** Differences of a few tenths of a dB between methods on one scene are within what a second seed could move.

## 2. Quality

### PSNR per scene (dB, 300 test views of `cam00`)

| Scene | 4DGaussians final | best (step) | paper | native-4D final | best (step) | paper | STG final | official (step) | best (step) |
|---|---|---|---|---|---|---|---|---|---|
| `coffee_martini` | 29.14 | 29.21 (12 000) | 27.34 | 28.19 | 28.22 (27 000) | 28.33 | 28.11 | 28.01 (10 000) | 28.38 (14 000) |
| `cook_spinach` | 31.62 | 32.35 (4 000) | 32.46 | 32.14 | 33.08 (9 000) | 32.93 | 32.41 | 32.48 (25 000) | 32.63 (22 000) |
| `cut_roasted_beef` | 32.32 | 32.74 (10 500) | 32.90 | 33.68 | 33.76 (15 000) | 33.85 | 32.35 | 32.53 (25 000) | 32.73 (29 000) |
| `flame_salmon_1` | 29.62 | 29.68 (12 500) | 29.20 | 29.06 | 29.10 (22 000) | 29.38 | 28.47 | 28.35 (12 000) | 28.58 (24 000) |
| `flame_steak` | 30.75 | 32.31 (8 500) | 32.51 | 29.93 | 32.83 (3 000) | 34.03 | 32.73 | 32.85 (25 000) | 33.20 (15 000) |
| `sear_steak` | 32.33 | 33.53 (7 000) | 32.49 | 32.39 | 33.21 (6 000) | 33.51 | 33.27 | 33.30 (25 000) | 33.68 (5 000) |
| **mean** | **30.96** | **31.64** | **31.15** | **30.90** | **31.70** | **32.01** | **31.22** | **31.25** | **31.53** |

Steps are those of the main optimisation (4DGaussians: fine stage, after 3 000 coarse steps). Paper values: 4DGaussians, arXiv 2310.08528, `tab:dynerf_comparison`; 4DGS native-4D, arXiv 2310.10642, `tab:psnr_breakdown`. Spacetime Gaussians' paper reports its six-model layout (32.05 dB), not comparable here; the one comparable published figure is `flame_salmon` at 10 000 steps, 29.17 dB, against 28.43 dB in this run at the same step.

**Against the papers.** 4DGaussians' final mean is 0.19 dB below its paper's (−1.76 to +1.80 dB per scene; its best mean, 31.64 dB, is above the paper's). 4DGS native-4D's best mean is 0.31 dB below its paper's; five scenes are within 0.30 dB, and `flame_steak` is 1.20 dB below (§2.4).

### SSIM and LPIPS (final sample, mean over the six scenes)

| Method | SSIM | LPIPS-AlexNet | LPIPS-VGG |
|---|---|---|---|
| 4DGaussians | 0.937 | 0.060 | see tables |
| 4DGS native-4D | 0.942 | 0.051 | see tables |
| Spacetime Gaussians full | 0.943 | 0.053 | see tables |

Per-scene values, and LPIPS-VGG, are in `results/n3dv/analysis/tables/runs_summary.csv` (`final_lpips` is VGG, `final_lpips_alex` AlexNet) and `table_official_readout.csv`.

### 2.1 No method wins on PSNR

The three means are within 0.32 dB at the end of the runs (30.90–31.22) and within 0.17 dB at their best (31.53–31.70); the per-scene ranking changes from scene to scene. With one seed, PSNR does not separate the methods. Spacetime Gaussians has a lower LPIPS-AlexNet and a higher SSIM than 4DGaussians on all six scenes (0.053 against 0.060; 0.943 against 0.937). 4DGS native-4D is close to Spacetime Gaussians on both, at a much higher cost (§3).

### 2.2 The reading point matters

4DGaussians and 4DGS native-4D do not settle: their best sample is often well before the end of the run. The gap between best and final is up to 1.56 dB for 4DGaussians (`flame_steak`) and 2.90 dB for 4DGS native-4D (`flame_steak`); for Spacetime Gaussians it is at most 0.47 dB (`flame_steak`). Figure `27_peak_and_degradation.png` shows every run relative to its own peak.

### 2.3 4DGaussians oscillates on its batch-2 scenes

From fine step 10 000 to the end, the evaluation PSNR of 4DGaussians on its four batch-2 scenes changes by 0.15–0.45 dB on average from one sample to the next (500 steps apart; up to 0.92 dB on `flame_steak`), with no steady trend; on the two batch-4 scenes the changes average under 0.1 dB. On the batch-2 scenes its final number therefore depends on where the run happens to stop. This also bears on Protocol B: a target close to its curve minimum is never met twice in a row (OPEN_DECISIONS §12).

### 2.4 `flame_steak`: a drift on the held-out camera

On `flame_steak` both 4DGaussians and 4DGS native-4D reach their best early and lose ground afterwards. For 4DGS native-4D the PSNR on `cam00` is 32.83 dB at step 3 000, 31.37 dB at 7 000, 28.15 dB at 13 000 and 29.93 dB at 30 000, while its training loss keeps falling. The SSIM stays at 0.95 (0.953, 0.954, 0.952, 0.954) and the evaluation L1 rises (0.0146 to 0.0271): the structure on the held-out view is kept and its colour and brightness drift, the training views being fitted ever more closely. The drop starts at step 4 000, before the primitive cap binds (reached at step 7 000), so the cap does not cause it. 4DGaussians shows the same pattern on the same scene (32.31 dB at fine step 8 500, 30.75 dB at the end); Spacetime Gaussians does not (33.20 best, 32.73 final). The same code runs as expected on the other five scenes. It is reported as it is, not rerun.

### 2.5 Spacetime Gaussians' dips are its opacity resets

Spacetime Gaussians' curves fall to about 13 dB at steps 3 000 and 6 000 and recover within one sample. These are its scheduled opacity resets (`opacity_reset_interval` 3 000, until step 10 000), part of the method, not a fault of the run.

## 3. Cost

| | 4DGaussians | 4DGS native-4D | Spacetime Gaussians full |
|---|---|---|---|
| training time per scene | 49–50 min (batch 2), 106–111 min (batch 4); mean 69 min | 404–483 min; mean 456 min | 81–96 min; mean 86 min |
| peak VRAM | 4.2–4.5 GB (batch 2), 11.2–12.7 GB (batch 4) | 12.3–19.6 GB | 5.0–5.5 GB |
| peak host RAM | 3.1–3.7 GB | 4.2–5.1 GB | 26–30 GB |
| primitives at the end | 112 000–123 000 | 2.65–2.71 M | 329 000–518 000 |
| final model on disk | 36–39 MB | 1 628–1 670 MB | 48–75 MB |

Times are training time only; the benchmark's own evaluations (300 views at every sample) are excluded and recorded separately (`benchmark_overhead_s`). The VRAM of 4DGS native-4D on `sear_steak` and `cook_spinach` covers only the part of the run after the resume (DISCLOSURES §10). Spacetime Gaussians holds the training images in host memory (DISCLOSURES §2), hence its RAM.

* **4DGS native-4D costs about 6.6 times the training time of 4DGaussians and 5.3 times that of Spacetime Gaussians**, with models 22–46 times larger, for a best PSNR within 0.2 dB of theirs. The cost comes from the method itself: the official configuration densifies until step 15 000 without a limit, and a step at 2.65 M primitives takes about 0.9 s on the L4.
* **Its best sample comes early on four scenes** (steps 3 000–15 000, i.e. 10–50% of the budget): the rest of the official budget mostly does not improve the held-out view. This is what makes Protocol B, which stops at a quality target, much cheaper for this method than Protocol A.
* **The model size reported for a run** (`storage.model_storage_mb`) is the file the method's official renderer loads. For 4DGS native-4D that is `chkpnt_best.pth`, the best checkpoint by training-time evaluation, so on `flame_steak` it is the step-3 000 model (668 MB) and on `sear_steak` an earlier one (1 171 MB); the final model of those runs is 1 657 MB and 1 628 MB (`model_storage_mb` of the last sample). The table above uses the final model (DISCLOSURES §12).

## 4. Figures kept in the repository

In `results/n3dv/analysis/figures/`:

* `08_psnr_vs_traintime.png` — PSNR against training time, per scene;
* `10_psnr_vs_imagesseen.png` — PSNR against images seen, per scene;
* `22_peak_vram_iters.png` — peak VRAM per run;
* `27_peak_and_degradation.png` — every run relative to its own peak;
* `30_quality_vs_cost_scatter.png` — best PSNR against training time, marker size the peak VRAM;
* `31_aggregate_quality_dots.png` — best PSNR, SSIM, LPIPS and L1 per scene and their means.

The interactive dashboard is `results/n3dv/analysis/benchmark_dashboard.html` (it loads Chart.js from a CDN).

## 5. Protocol B: time to the same quality

Each run trains until its evaluation L1 on the 300 test views reaches the scene's target, `1.05 x` the largest of the three methods' minimum L1 on the Protocol A curves ([PROTOCOL_B_CALIBRATION.md](../docs/PROTOCOL_B_CALIBRATION.md)). Checks are adaptive (sparse far from the target, every 2 minutes of training near it), the run stops when 2 of its last 3 checks are at or below the target, and the reported time is the **first crossing of that confirmed episode**, found to 30 s of training by an ordered scan of model copies kept in host memory (METHODOLOGY_MULTIVIEW §7). Runs of 2026-12-08/09, one NVIDIA L4, commit `a58497f`; every restored copy rendered as when it was kept (`restore_verified`).

### First crossing (minutes of training; steps in brackets)

| Scene | 4DGaussians | 4DGS native-4D | Spacetime Gaussians full | fastest |
|---|---|---|---|---|
| `coffee_martini` | 28.4 (5 973) | > 193.6 ¹ | **21.4** (7 204) | Spacetime Gaussians |
| `cook_spinach` | **13.3** (6 217) | 17.4 (2 649) | 32.0 (11 750) ² | 4DGaussians |
| `cut_roasted_beef` | **9.5** (4 840) | 15.1 (2 372) | 9.7 (3 249) | 4DGaussians, Spacetime Gaussians (within 0.2 min) |
| `flame_salmon_1` | 26.2 (5 620) | 163.6 (11 496) | **24.2** (7 666) | Spacetime Gaussians |
| `flame_steak` | 7.2 (4 000) ³ | 14.5 (2 273) | **4.5** (1 364) | Spacetime Gaussians |
| `sear_steak` | 11.6 (5 306) | 33.0 (4 250) | **4.5** (1 354) | Spacetime Gaussians |

Steps are total steps (4DGaussians: coarse 3 000 included). ¹ Not confirmed within 193.6 minutes of training (13 098 steps), when the run was stopped at its credit ceiling: three isolated hits (157.4, 185.5 and 191.6 minutes; best L1 0.02164 against a target of 0.022278), each followed by checks above the target, so 2 of 3 checks never came. A lower bound. On its Protocol A curve the same rule gives about 159 minutes (first touch at 104). ² Spacetime Gaussians touched the target at 12.0 minutes on `cook_spinach`; the episode was broken by its scheduled opacity resets and confirmed only at 32.0 minutes (DISCLOSURES §14). ³ An upper bound: 4DGaussians was already below the target at fine step 768 (6.6 minutes), before the protocol's minimum of 1 000 fine steps.

### At the crossing

| | 4DGaussians | 4DGS native-4D | Spacetime Gaussians full |
|---|---|---|---|
| model on disk | 28–33 MB | 476–1 654 MB | 52–107 MB |
| images seen | 8 000–23 892 | 9 092–45 984 | 2 708–23 500 |
| peak VRAM of the run | 3.5–12.0 GB | 7.7–14.6 GB | 4.7–5.0 GB |
| PSNR at the crossing | 28.25–32.84 dB | 28.69–33.14 dB | 28.03–32.42 dB |

Per-run values: `results/n3dv/analysis/tables/runs_summary.csv` (`fc_*` columns) and the JSON `first_crossing` record of each run.

### Reading

* **Spacetime Gaussians reaches the target first on four scenes of six**, 4DGaussians on two (`cook_spinach`, and `cut_roasted_beef` within 0.2 minutes of Spacetime Gaussians). Where Spacetime Gaussians is slow (`cook_spinach`), its own scheduled opacity resets break its first episode.
* **4DGS native-4D is the slowest on five scenes of six** (on `cook_spinach` Spacetime Gaussians is slower, because of its resets), at 1.3 to more than 9 times the fastest method's time (`coffee_martini`: over 193.6 minutes against 21.4); the gap is largest on `sear_steak`, `flame_salmon_1` and `coffee_martini`, where its curve hovers around the target for a long time (`flame_salmon_1`: first touch at 116 minutes, five unconfirmed hits, confirmed crossing at 164). Its model at the crossing is 15–58 times 4DGaussians' and 4.5–30 times Spacetime Gaussians'.
* **On `flame_steak`, `sear_steak` and `cook_spinach` native-4D crosses during its best phase**, before the drift of Protocol A (DISCLOSURES §13): its Protocol B time is the time to that phase.
* **The Protocol A curves do not predict the Protocol B crossing well here**: the crossing interpolated on the A curve of the same method and scene differs from the real one by a median 33% (7 of 17 within 25%), against 7% in the monocular study (OPEN_DECISIONS §12). Near the target the curves are flat and noisy, so a second training run crosses at a different time; reading Protocol B on the Protocol A curves alone would not have been reliable.

## 6. Final comparison, scene by scene

`results/analysis/scripts/n3dv_final.py` (run by `run_all.sh` for the multi-view study only) puts the two protocols side by side: `results/n3dv/analysis/tables/table_final_comparison.csv` has one row per scene and method with the per-scene rank on each criterion, `table_final_summary.csv` one row per method, and `figures/45_final_scene_comparison.png` draws them.

![Final comparison, scene by scene](../results/n3dv/analysis/figures/45_final_scene_comparison.png)

### Wins over the six scenes

| Criterion | 4DGaussians | 4DGS native-4D | Spacetime Gaussians full |
|---|---|---|---|
| Protocol A, best PSNR | 2 | 2 | 2 |
| Protocol A, final PSNR | 2 | 1 | 3 |
| Protocol A, final LPIPS-AlexNet | 0 | 2 | 4 |
| Protocol A, shortest training at the official budget | 4 | 0 | 2 |
| Protocol A, smallest model | 6 | 0 | 0 |
| Protocol B, first to the target | 2 | 0 | 4 |
| Protocol B, smallest model at the target | 6 | 0 | 0 |

### Means and medians over the six scenes

| | 4DGaussians | 4DGS native-4D | Spacetime Gaussians full |
|---|---|---|---|
| Protocol A, final / best PSNR (dB) | 30.96 / 31.64 | 30.90 / 31.70 | 31.22 / 31.53 |
| Protocol A, final SSIM / LPIPS-AlexNet | 0.937 / 0.060 | 0.942 / 0.051 | 0.943 / 0.053 |
| Protocol A, training (min, mean) | 69 | 456 | 86 |
| Protocol A, final model (MB, mean) | 38 | 1 648 | 56 |
| Protocol B, time to the target (min, median) | 12.5 | 25.2 ¹ | 15.5 |
| Protocol B, model at the target (MB, median) | 32 | 621 | 71 |

¹ Including `coffee_martini` at its lower bound (193.6 minutes).

### What the benchmark says

1. **Reconstruction quality does not separate the three methods.** With one run per configuration their mean PSNR is within 0.32 dB at the end of the official budgets and within 0.17 dB at the best samples, each method wins the best PSNR on two scenes, and the ranking changes from scene to scene. Spacetime Gaussians and 4DGS native-4D have the lower LPIPS (better perceptual similarity) on most scenes.
2. **Cost does separate them, by an order of magnitude.** At their official budgets 4DGS native-4D trains 5–7 times longer than the other two and stores models of about 1.6 GB, against 30–40 MB for 4DGaussians and 50–75 MB for Spacetime Gaussians.
3. **At equal quality, Spacetime Gaussians and 4DGaussians are the fastest.** Spacetime Gaussians reaches the common target first on four scenes, 4DGaussians on two; 4DGS native-4D is never first and is 6 to more than 9 times slower on the two hardest scenes (`flame_salmon_1`, `coffee_martini`), where its evaluation L1 hovers around the target for hours.
4. **4DGaussians has the smallest models on every scene, at both protocols**, 15–58 times smaller than 4DGS native-4D's and 30–60% smaller than Spacetime Gaussians'.
5. **Two behaviours shape the reading of single numbers:** 4DGaussians and 4DGS native-4D do not settle at the end of their budgets (best and final PSNR differ by up to 1.6 and 2.9 dB), and Spacetime Gaussians' scheduled opacity resets can delay its confirmation of a target (`cook_spinach`).
6. **The Protocol A curves do not predict Protocol B in this setting** (median error 33%): the Protocol B times come from real runs.

**Limits.** One run per method and scene (one seed), one GPU type (NVIDIA L4), the six N3DV scenes at full length; Spacetime Gaussians as one 300-frame model rather than its paper's six; 4DGS native-4D with a primitive cap on the scenes that would not fit 24 GB (DISCLOSURES_MULTIVIEW §10).
