# Methodology

How the benchmark measures dynamic Gaussian Splatting methods, in both of its settings: a single moving camera (D-NeRF) and a rig of fixed cameras (Neural 3D Video, N3DV). Everything in sections 1–4 is shared by the two; section 5 lists what had to be aligned in each setting. Results are in [RESULTS.md](RESULTS.md), the caveats that go with them in [CAVEATS.md](CAVEATS.md), and the choices made along the way in [DECISIONS.md](DECISIONS.md).

## 1. What is compared

Five dynamic methods were studied ([REFERENCES.md](REFERENCES.md), [papers_comparison_table.pdf](papers_comparison_table.pdf)); four were benchmarked, each in the setting its code supports.

| Method | Official code | How it represents motion | D-NeRF | N3DV |
|---|---|---|---|---|
| **Deformable-3DGS** (Yang et al., CVPR 2024) | [ingra14m/Deformable-3D-Gaussians](https://github.com/ingra14m/Deformable-3D-Gaussians) | one set of 3D Gaussians plus a small network (MLP) that moves them over time | notebook 01 | — (single-camera only) |
| **4DGaussians** (Wu et al., CVPR 2024) | [hustvl/4DGaussians](https://github.com/hustvl/4DGaussians) | one set of 3D Gaussians plus a factorised space-time grid (HexPlane) and a light decoder | notebook 02 | notebook 05 |
| **4DGS native-4D** (Yang et al., ICLR 2024) | [fudan-zvg/4d-gaussian-splatting](https://github.com/fudan-zvg/4d-gaussian-splatting) | Gaussians that are four-dimensional: each one also has an extent in time | notebook 03 | notebook 06 |
| **Spacetime Gaussians** (Li et al., CVPR 2024) | [oppo-us-research/SpacetimeGaussians](https://github.com/oppo-us-research/SpacetimeGaussians) | Gaussians whose opacity rises and fades over time and that move along a polynomial path; a small network turns features into colour (`ours_full`) | — (needs many cameras) | notebook 07 |

The fifth, **Dynamic 3D Gaussians** (Luiten et al., 3DV 2024), was part of the multi-view study and was set aside before any run ([DECISIONS.md](DECISIONS.md#dynamic-3d-gaussians-set-aside)).

**The rule for every method: its official training code.** Each notebook clones the method's repository at run time. The only changes are a monitor hook appended to `train.py` (§3), configuration overrides needed to align the protocol (§5) and environment fixes for current machines. The few places where the multi-view notebooks go further are listed in [CAVEATS.md](CAVEATS.md#changes-to-upstream-code).

## 2. The two settings

| | D-NeRF (monocular) | Neural 3D Video (multi-view) |
|---|---|---|
| What is filmed | synthetic objects, one moving camera | a real kitchen, 18–21 fixed synchronised cameras |
| Scenes | 8: `bouncingballs`, `hellwarrior`, `hook`, `jumpingjacks`, `lego`, `mutant`, `standup`, `trex` | 6: `coffee_martini`, `cook_spinach`, `cut_roasted_beef`, `flame_salmon_1`, `flame_steak`, `sear_steak` |
| Images per instant | one (a single camera moving around the object) | one per camera; 300 frames (10 s at 30 fps) |
| Resolution | 800×800 | 1352×1014 (half of the native 2704×2028, as every method's official config) |
| Test views | the 20 test images of each scene | camera `cam00`, held out by the dataset itself: 300 test images |
| Background | black (§5.1) | real background |
| GPU | NVIDIA Tesla T4, 16 GB (Google Colab) | NVIDIA L4, 24 GB (lightning.ai Studio) |
| Software | the Colab image of the time of the runs | Python 3.12.11, PyTorch 2.8.0 + CUDA 12.8 |
| Runs | 46 (3 methods × 8 scenes × 2 protocols, minus `lego` for 4DGS native-4D) | 36 (3 methods × 6 scenes × 2 protocols) |

Training time and peak memory are properties of the pair (method, GPU), so **every run of a study used the same GPU type, one run at a time**. Times are not comparable across the two studies.

## 3. How the measurements are taken

### 3.1 The monitor

Each repository calls a function of its own at every training step. The notebooks append a few lines to `train.py`, just before `if __name__ == "__main__":`, that wrap that function with a monitor:

```python
import os as _bench_os
if _bench_os.environ.get('BENCH_CONFIG'):
    import benchmark_monitor as _bench
    training_report = _bench.make_hook(training_report)
```

Python resolves global names at call time, so the training loop calls the wrapped version. Without the `BENCH_CONFIG` variable the file behaves exactly as upstream, and a pristine copy is kept as `train.py.orig`. The monitor reads the loop state (step, scene, render function, stage) from the function's arguments. Spacetime Gaussians has no `training_report`: the monitor wraps `controlgaussians`, which its loop calls once per step, and reads what that narrower function does not receive (render function, background) from the calling frame, without writing to it.

In notebooks 05–07 the monitor core is **byte-identical** in the three files (between `# === BENCHMARK MONITOR CORE ===` markers); everything specific to one repository sits in a short glue block after it.

### 3.2 What is recorded at every sample

* **Quality on the test views**: PSNR, SSIM, LPIPS and the evaluation L1 (§3.3), computed with each repository's own `psnr`, `ssim` and `l1_loss` (the same formulas in all of them) and with the `lpipsPyTorch` module that every repository bundles (identical files, called on images in [0, 1] as the repositories call it). LPIPS uses the VGG backbone; the multi-view runs also record the AlexNet backbone (`lpips_alex`), because two of the N3DV papers report that one.
* **Cost**: training time **net of the benchmark's own work** (evaluation, writing results, saving checkpoints), steps, images seen (steps × views per step), number of Gaussians, peak GPU memory (polling `nvidia-smi` every 2 s, for the whole device) and, in the multi-view study, peak host memory of the training processes.
* **Model size** (§3.4): at the end of each run, and in the multi-view study at every sample as well.

Every run writes one JSON file per protocol, `<run>/benchmark/benchmark_<protocol>.json`, with its configuration and all its samples. These files are in [`results/`](../results/README.md).

### 3.3 The evaluation loss: L1

The common loss is the **mean L1 error on the test views**. It is the part of the training loss that all methods share (Deformable-3DGS and 4DGS native-4D add a D-SSIM term, 4DGaussians does not), and what the repositories themselves log as `l1_test`. The other terms of the training losses (grid smoothness, motion, sparsity) depend only on the model parameters, never on an image, so they have no test counterpart. PSNR is a logarithm of the L2 error and is the number papers publish; both are recorded.

### 3.4 Model size

The size of a model is the size of **the files the method's official renderer needs**, nothing else. Which files those are was checked by removing files from a copy of a finished run and rendering again (monocular), and by tracing the files the official rendering opens and rendering a copy reduced to them, which must give byte-identical images (multi-view).

| Method | Files that count |
|---|---|
| Deformable-3DGS | `cfg_args`, `point_cloud.ply`, `deform.pth` |
| 4DGaussians | `cfg_args`, `point_cloud.ply`, `deformation.pth` (not `deformation_table.pth` / `deformation_accum.pth`, used only by densification) |
| 4DGS native-4D | the model tensors inside `chkpnt_best.pth` (about one third of the file; the optimizer state and densification statistics are left out), plus its environment map when the config enables one |
| Spacetime Gaussians | `point_cloud.ply`, plus `point_cloud.pt` (the colour decoder) for `ours_full` |

For 4DGS native-4D the figure is bytes of tensors, for the others bytes on disk: a negligible difference, but a difference of definition. In the multi-view study the monitor also saves a **snapshot** of the model at every Protocol A sample, with the method's own save routine, so the size is known at every point of the curve (and the evolution of the reconstruction can be rendered afterwards). Snapshot writing is excluded from the training time.

## 4. The two protocols

Every method is scored on **quality** and on **cost**, in two ways.

### 4.1 Protocol A: train to a budget

* **D-NeRF: the same 30 000 steps for every method**, sampled every 1 000 steps. 4DGaussians counts its 3 000 coarse steps in that total, which matches the 3 000-step warm-up of Deformable-3DGS (§5.1). Question: *at equal steps, which method reconstructs best?*
* **N3DV: each method at its official budget**, sampled about 30 times per run:

  | Method | Steps | Views per step | Images seen | Samples |
  |---|---|---|---|---|
  | 4DGaussians | 3 000 coarse + 14 000 fine | 2 (4 on `coffee_martini`, `flame_salmon_1`) | 34 000 or 68 000 | every 500 fine steps |
  | 4DGS native-4D | 30 000 | 4 | 120 000 | every 1 000 steps |
  | Spacetime Gaussians `ours_full` | 30 000, one model for the 300 frames | 2 | 60 000 | every 1 000 steps |

  Question: *run as its authors run it, how well does each method reconstruct, and at what cost?* The monocular study had shown that a step is not a common unit of work (the views per step differ), and a common 30 000 would have run 4DGaussians at nearly twice its official budget ([DECISIONS.md](DECISIONS.md#6-protocol-a-budget)). Methods are compared on time and images seen, not on steps.

Schedules (learning rates, densification) are left at the upstream values in both studies.

### 4.2 Protocol B: train to a quality target

Each run trains until its evaluation L1 reaches a target common to all methods on that scene; what it cost to get there is the result. Question: *what does the same quality cost?*

**The target** is calibrated on the Protocol A curves:

    target(scene) = 1.05 × max over methods ( minimum evaluation L1 on that method's Protocol A curve )

that is, 5% above the worst of the methods' best values. The minimum of the curve is used, not the last sample, because 4DGS native-4D degrades after an early peak. The 5% margin keeps the slowest method from meeting the target only where its curve is flat and noisy.

**The reported cost is that of the first crossing**, not of the moment the run stops: confirming the crossing takes a few more checks, and that delay differs by method. No hit counts before 1 000 steps of the main stage.

| | D-NeRF | N3DV |
|---|---|---|
| Checks | every 30 s of training, on all test views | all 300 views; sparse far from the crossing predicted by the method's own Protocol A curve, every 2 min of training near it |
| Stop | 2 consecutive checks at or below the target | 2 of the last 3 checks at or below the target |
| First crossing | the first of those hits | found to 30 s: between checks the model is copied to host memory every 30 s; at the stop the copies are evaluated in order and the first one at or below the target is the crossing |
| Safety cap | 60 000 steps | 2.5 × the predicted time + 30 min |

The N3DV rules are different because one check there renders 300 views (about a minute on the L4), and because the evaluation L1 of some runs moves by more than 5% from one check to the next, so "two in a row" could never confirm ([DECISIONS.md](DECISIONS.md#12-protocol-b-sampling-and-stopping)). A restored copy must render exactly as it did when it was kept, and every multi-view run passed that check (`first_crossing.restore_verified`).

### 4.3 The targets

Identical in the three notebooks of each study.

**D-NeRF** (Protocol A of 30 000 steps; minimum L1 and its step):

| Scene | Deformable-3DGS | 4DGaussians | 4DGS native-4D | Set by | Target |
|---|---|---|---|---|---|
| bouncingballs | 0.002063 @29k | 0.002843 @13k | 0.004841 @18k | native-4D | **0.005083** |
| hellwarrior | 0.001894 @29k | 0.002581 @27k | 0.005103 @10k | native-4D | **0.005358** |
| hook | 0.003120 @28k | 0.004303 @27k | 0.005956 @4k | native-4D | **0.006253** |
| jumpingjacks | 0.002152 @30k | 0.002414 @25k | 0.004391 @4k ¹ | native-4D | **0.004610** |
| lego | 0.012148 @15k | 0.012825 @10k | not evaluable | 4DGaussians | **0.013466** |
| mutant | 0.001653 @29k | 0.002410 @26k | 0.002958 @11k | native-4D | **0.003106** |
| standup | 0.001234 @30k | 0.001633 @27k | 0.002065 @10k | native-4D | **0.002168** |
| trex | 0.002157 @30k | 0.003803 @24k | 0.005517 @4k ¹ | native-4D | **0.005793** |

¹ From a partial run (stopped at 15 000 and 6 000 steps on the T4), long after its peak.

**N3DV** (300 frames, official budgets; step of the minimum in brackets, fine steps for 4DGaussians):

| Scene | 4DGaussians | 4DGS native-4D | Spacetime Gaussians | Set by | Target |
|---|---|---|---|---|---|
| coffee_martini | 0.01984 (12 000) | 0.02122 (21 000) | 0.02079 (16 000) | native-4D | **0.022278** |
| cook_spinach | 0.01475 (4 000) | 0.01416 (9 000) | 0.01469 (22 000) | 4DGaussians | **0.015487** |
| cut_roasted_beef | 0.01516 (11 500) | 0.01381 (15 000) | 0.01573 (29 000) | Spacetime | **0.016517** |
| flame_salmon_1 | 0.01794 (7 000) | 0.01928 (19 000) | 0.01978 (18 000) | Spacetime | **0.020770** |
| flame_steak | 0.01588 (1 500) | 0.01465 (3 000) | 0.01439 (5 000) | 4DGaussians | **0.016678** |
| sear_steak | 0.01473 (7 000) | 0.01526 (3 000) | 0.01420 (2 000) | native-4D | **0.016021** |

## 5. Aligning the methods

A difference between methods is **removed** when it can be equalised without changing what a method is, and **declared** when equalising it would measure a configuration nobody runs.

### 5.1 D-NeRF

* **Resolution 800×800 for all.** The 4DGS native-4D config halves the images (`resolution: 2`); it is forced to 1, as its paper does for its published table. Every sample records `eval_resolution`.
* **Black background for all.** 4DGS native-4D multiplies the ground truth by its alpha channel, so its ground truth is always black; telling it to render on white makes training collapse (PSNR from 23 to 11.8 dB). The other two methods are run on black as well. The choice matters: Deformable-3DGS on `bouncingballs` gains 2.52 dB on white, because a plain background is easy to reconstruct.
* **30 000 steps, split the same way:**

  | | static warm-up | dynamic optimisation | total |
  |---|---|---|---|
  | Deformable-3DGS | 3 000 | 27 000 | 30 000 |
  | 4DGaussians | 3 000 (coarse) | 27 000 (fine) | 30 000 |
  | 4DGS native-4D | none | 30 000 | 30 000 |

  The upstream defaults were 40 000 (Deformable-3DGS) and 20 000 (the other two), so at 30 000 Deformable-3DGS is still improving and the other two are past their usual budget.
* **4DGaussians with its official per-scene configs.** Recent `mmcv` no longer provides the config loader the repository imports, so without help it silently ran with generic settings. The notebook writes a small `mmcv.py` shim that loads the official per-scene file; budget and background are written into a derived config, because the file overrides the command line.
* **4DGS native-4D keeps its per-scene views per step** (declared): 1 on `hellwarrior`, 2 on `bouncingballs` and `lego`, 8 on `hook`, `mutant`, `standup`, 16 on `jumpingjacks`, 24 on `trex`, by gradient accumulation. At equal steps it therefore sees up to 24 times more images; the `images_seen` column and the equal-budget analysis in [RESULTS.md](RESULTS.md#equal-budget-three-definitions) account for it.
* **Other settings.** The methods' own periodic evaluation is disabled (the monitor evaluates), all 20 test views are used, LPIPS uses VGG (what Deformable-3DGS and 4DGS native-4D state; for 4DGaussians the VGG value, 0.0158, matches its published 0.0155, AlexNet gives 0.0071).

### 5.2 N3DV

**Removed:**

| Difference | How |
|---|---|
| Evaluation resolution | frames extracted once at 1352×1014; every method told not to halve them again |
| Test split | `cam00`, which all three repositories' own rules select, over the whole window |
| Temporal window | all 300 frames for every method, as the three papers report |
| Initial point cloud | 4DGaussians and 4DGS native-4D start from **one shared** dense COLMAP reconstruction of the first frame (poses from the dataset), each then applying its own downsampling cap (≤ 40 000 and ≤ 300 000 points) |
| LPIPS code | the module the three repositories bundle, called the same way |
| Metric code | each repository's own (identical) `psnr`, `ssim`, `l1_loss` |
| Sampling density | about 30 samples per run |

**Declared:**

| Difference | Why it is kept |
|---|---|
| Steps and views per step (§4.1) | each method's official N3DV settings; compare on time and images seen |
| Spacetime Gaussians: `ours_full` only, **one model for the 300 frames** | its paper uses six 50-frame models; one model is a configuration the method supports and makes Protocol B defined for it ([DECISIONS.md](DECISIONS.md#2-temporal-window-and-one-spacetime-gaussians-model)) |
| Spacetime Gaussians: a COLMAP point cloud per frame | part of the method; it gives its primitives their spread in time |
| 4DGS native-4D: learned environment map on `coffee_martini` and `flame_salmon_1` | official per-scene config; counted in its model size |
| 4DGS native-4D: at most 2 660 000 primitives | the official config does not fit 24 GB on `cook_spinach` ([DECISIONS.md](DECISIONS.md#13-a-primitive-cap-for-4dgs-native-4d)) |
| Model-size definitions (§3.4) | each is what that method needs to render |
| Densification settings, hence the number of Gaussians | a hyper-parameter choice, not a property of the representation |
| LPIPS backbone used by the papers | both backbones are recorded |

**What each notebook adds** beyond configuration:

* **05, 4DGaussians**: makes two hard-coded frame counts (300) readable from the configuration; at 300 frames they keep the upstream value. The repository's values are followed where its paper disagrees (views per step 2 or 4, not 1; point cloud ≤ 40 000, not 100 000).
* **06, 4DGS native-4D**: writes the dataset in the layout its converter would produce, with the converter's pose arithmetic reimplemented line by line, and `time_duration: [0, 10]` as in the official configs.
* **07, Spacetime Gaussians**: runs the repository's own preparation functions on the shared frames, keeps the training images in host memory as 8-bit integers (upstream options `--data_device cpu --gtisint8 1`) and releases a duplicate decoded copy of each frame that would not fit in 62 GB of RAM.

## 6. Checks against the papers

* **D-NeRF.** Deformable-3DGS on `bouncingballs`: 40.64 dB against 41.01 published (SSIM 0.9957 against 0.9953, LPIPS 0.0090 against 0.0093), at 30 000 instead of 40 000 steps. 4DGaussians: 37.08 dB against 40.62, but LPIPS within 3% (0.0160 against 0.0155); the PSNR gap is the background (its paper uses white, worth about +2.5 dB). 4DGS native-4D publishes only an eight-scene mean (34.09 dB). The ranking matches the papers' own averages.
* **N3DV.** Per-scene comparisons with the published tables are in [RESULTS.md](RESULTS.md#2-multi-view-study-n3dv). This check found a real error before the study ran: the shared COLMAP stage first built reflected cameras, and 4DGaussians reached 25.3 dB instead of about 32 ([DECISIONS.md](DECISIONS.md#corrections-made-before-the-runs)).

## 7. Limitations

* **One run per method, scene and protocol**, one seed. Run-to-run differences of a few tenths of a dB are expected.
* **Schedules are not rescaled** to the budget; in D-NeRF this penalises Deformable-3DGS slightly (below its usual 40 000 steps).
* **A step is not the same work** for every method (views per step differ); compare on time or images seen.
* **The number of Gaussians** reflects densification settings, not the representation.
* **Training times also measure the quality of each CUDA implementation**, and they belong to one GPU type per study.
* **Rendering speed (FPS) is not measured.**
* **Not evaluable or incomplete runs**: `lego` for 4DGS native-4D (its run ends without any evaluation; not investigated); its D-NeRF Protocol A runs on `trex` and `jumpingjacks` are partial; its N3DV Protocol B run on `coffee_martini` stopped before a confirmed crossing.
* **`lego`** has a known mismatch between its training and test splits (reported by the Deformable-3DGS authors); the standard split is used.
