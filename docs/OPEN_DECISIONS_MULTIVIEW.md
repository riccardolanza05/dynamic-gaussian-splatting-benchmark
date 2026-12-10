# Open decisions, multi-view study

The multi-view extension rests on a number of **judgement calls, not facts**. This page lists them: what was decided and why, what is still open, and what each alternative would cost. Each entry says what is implemented today, so that a decision is taken with the trade-off in view and not discovered when the tables are already built.

The decisions keep their original numbers, because the code and the other documents refer to them by number. Three were taken on 2026-10-02 and one on 2026-10-09. **On 2026-10-13 the budget was faced: Spacetime Gaussians is run as one `ours_full` model on the whole 300-frame window, not as six 50-frame models in two variants** (decisions 2 and 3). That settles decisions 3, 7 and 8. The pilot run it was conditional on was made on 2026-10-13 and accepted on 2026-10-14, with upstream's hyper-parameters (sub-point 2a). On 2026-10-14 the GPU was fixed (decision 4: one L4 machine and the existing Studio's software for the whole study). Still open: the 50-frame study (2b) and, new, how many views Protocol B evaluates (decision 10). Two earlier decisions lapsed because the method they concerned was set aside. For each open one the table says when it will be taken.

| # | Decision | Status | Implemented today |
|---|---|---|---|
| [1](#1-iteration-budget-of-dynamic-3d-gaussians) | Protocol A budget of Dynamic 3D Gaussians | **lapsed** (method set aside, 2026-10-02) | — |
| [2](#2-temporal-window) | Temporal window | **decided 2026-10-02**: 300 frames is the main study. **Decided 2026-10-13**: Spacetime Gaussians covers it with **one model**; pilot run made and accepted (2026-10-14), upstream hyper-parameters (2a). Open: whether the 50-frame study is still run (2b) | `NUM_FRAMES = 300` by default; one model with `--set STG_BLOCK_FRAMES=300` (the default is still six blocks of 50) |
| [3](#3-which-spacetime-gaussians-model) | Spacetime Gaussians variant | **decided 2026-10-13**: `ours_full` only. This replaces the choice of 2026-10-02 (both variants, as two rows) | `ours_lite` is still the notebook's default: the runs pass `--set STG_MODEL=ours_full` |
| [4](#4-which-gpu) | Which GPU the whole study runs on | **decided 2026-10-14**: one NVIDIA L4 (24 GB) machine, lightning.ai `g6.4xlarge` (16 vCPUs, 62 GB of host memory), interruptible, on the existing Studio and its environment (Python 3.12.11, PyTorch 2.8.0+cu128), for all three methods | chosen when the machine is started; host memory is recorded per run |
| [5](#5-how-to-configure-dynamic-3d-gaussians-on-n3dv) | Configuration of Dynamic 3D Gaussians on N3DV | **lapsed** (method set aside, 2026-10-02) | — |
| [6](#6-the-protocol-a-budget) | Protocol A budget | **decided 2026-10-02**: each method at its official N3DV budget | 3 000 + 14 000 for 4DGaussians, 30 000 for the other two |
| [7](#7-protocol-b-on-the-300-frame-window) | Protocol B on the 300-frame window | **settled 2026-10-13** by decision 2: with one Spacetime Gaussians model, Protocol B is defined on 300 frames for all three methods | notebook 07 accepts a Protocol B run when the window is one model; the targets are still empty |
| [8](#8-a-temporally-subsampled-window) | A temporally subsampled window (one frame in six) | **decided 2026-10-13**: not run | not implemented |
| [9](#9-lpips-backend) | LPIPS: which code computes it | **decided 2026-10-09**: the module the three repositories bundle, which was verified to be the same in all three | `lpipsPyTorch` from each repository, VGG as `lpips` and AlexNet as `lpips_alex` |
| [11](#11-the-unsynchronised-camera-of-coffee_martini) | `cam13` of `coffee_martini`, which is not synchronised | **decided 2026-10-15**: used as released, as the three repositories do | no camera is excluded |
| [10](#10-how-many-views-protocol-b-evaluates) | How many views Protocol B evaluates to decide when to stop | **open** (2026-10-14), to be discussed with the project's collaborators before the Protocol B runs; mostly moot if decision 12 is adopted | all of them (300 views) |
| [12](#12-protocol-b-read-on-the-protocol-a-curves) | Protocol B read on the Protocol A curves, with a few real Protocol B runs as a check | **proposed 2026-12-02** by the study owner, to be confirmed with the project's collaborators | the per-sample cost is recorded (peaks and model snapshots); the reading itself is an analysis step, not written yet |

**Irreversible ones.** Changing the GPU (4) or the main window (2) after the runs means rerunning everything. The others are a knob, one notebook to rerun, extra runs in separate folders, or an analysis step.

---

## Refresher: what is measured, and how the three methods differ

### The two protocols

Every method is scored on two axes: **quality** (PSNR, SSIM, LPIPS and L1 on the held-out views) and **cost** (training time, peak VRAM, model size on disk).

* **Protocol A — official budget.** Every method trains for the number of optimisation steps its authors use on this dataset, and the quality it reaches is compared with what it cost. It answers *"run as its authors run it, how well does each method reconstruct, and at what cost?"*. Until 2026-10-02 Protocol A gave every method the same 30 000 steps, as in the monocular study; see decision 6.
* **Protocol B — fixed quality.** Every method trains until its test L1 drops below a per-scene target, and what it cost to get there is compared. It answers *"what does this quality cost?"*. The targets are derived from the Protocol A results, so Protocol B always runs after Protocol A.

### The dataset

**N3DV** (*Neural 3D Video*): 18 to 21 fixed cameras, synchronised except `cam13` of `coffee_martini` (decision 11), film a kitchen with a person moving in it. Each scene is 300 frames, 10 seconds at 30 fps. Camera `cam00` is held out for testing, as the dataset's own README states.

### The three methods, in one line each

| Method | How it represents motion | Consequence for this page |
|---|---|---|
| **4DGaussians (Wu)**, notebook 05 | One set of "canonical" 3D Gaussians plus a small network (HexPlane grid + MLP) that, given a time *t*, says how much to move, rotate and scale each Gaussian. | **One model for the whole sequence.** |
| **4DGS native-4D (Fudan)**, notebook 06 | The Gaussians are four-dimensional: they have an extent in time too. Rendering instant *t* means "slicing" each 4D Gaussian into a 3D one. | **One model for the whole sequence.** |
| **Spacetime Gaussians (Li)**, notebook 07 | Each Gaussian has an opacity that rises and fades over time and a polynomial trajectory. | Its official configuration covers a block of 50 frames, and its paper covers 300 frames with six models. **This study trains one model on the 300 frames** (decision 2). |

A fourth method, **Dynamic 3D Gaussians (Luiten)**, was part of the study until 2026-10-02. Why it was set aside is in [its own section](#dynamic-3d-gaussians-set-aside-2026-10-02).

---

## 2. Temporal window

**Where:** cell 0.1 of the three notebooks, the variable `NUM_FRAMES`.

**Decided 2026-10-02: the main study uses all 300 frames; a secondary study uses the first 50.**

**Decided 2026-10-13: on the 300-frame window Spacetime Gaussians is trained as one model, not as six 50-frame models.** The reasons, the conditions and what it costs are in [its own section](#spacetime-gaussians-at-300-frames-one-model-decided-2026-10-13) below. A study on 50 frames only was considered the same day and rejected, because it gives up the comparison with the papers for all three methods.

### What the window is

Each scene is a 10-second video at 30 fps, 300 frames. The *window* is how many consecutive frames each method reconstructs. The test is always `cam00` inside the window: 300 test images, or 50.

### Why 300 is now the main window

Until 2026-10-02 the main window was 50 frames, for one reason: Dynamic 3D Gaussians costs a fixed number of steps *per frame* (108 000 steps at 50 frames, 608 000 at 300), so 50 was the longest window in which four methods fitted on one rented GPU. With that method set aside, the constraint is gone, and all three remaining methods run on 300 frames, which is what their papers report:

| Method | Published N3DV result, 300 frames, 1352×1014 | Source |
|---|---|---|
| 4DGaussians | 31.15 dB PSNR, 0.049 LPIPS (backbone not stated) | its paper, Table 3; per scene in its appendix, Table 6 |
| 4DGS native-4D | 32.01 dB PSNR, 0.055 LPIPS (AlexNet) | its paper, Table 1 (average only) |
| Spacetime Gaussians, full | 32.05 dB PSNR, 0.044 LPIPS (AlexNet) | its paper, Appendix B, Table 6 |
| Spacetime Gaussians, lite | 31.59 dB PSNR, 0.047 LPIPS (AlexNet) | same table |

The LPIPS figures are not all the same quantity: see decision 9.

**What 300 frames buys.** The comparison with the papers, which the 50-frame window did not allow. In the monocular study that comparison was the quality check ([METHODOLOGY.md](METHODOLOGY.md) §7): it is what revealed the white/black background issue. An error common to all methods — poses converted wrongly, a wrong test split, a different resolution — moves every method by a similar amount, leaves the ranking plausible, and is visible only against an external number.

**What 300 frames costs.**

* **4DGaussians and 4DGS native-4D**: the same number of steps as at 50 frames, since each builds one model for the window. What grows is the data: six times the frames to extract and to load, and each evaluation renders 300 test views instead of 50.
* **Spacetime Gaussians**: 300 per-frame COLMAP reconstructions per scene instead of 50, and, run as in its paper, six times the training (six independent 50-frame models per scene). That made it the method that dominated the budget, which is why it is now run as one model (below).
* **Disk**: estimated 13–18 GB of extracted frames per scene (2–3 MB per PNG, about 20 cameras, 300 frames), against 2–3 GB at 50 frames. An estimate; the runs record the real figure (`scene_data_mb`).

### What the 50-frame study is for

It is kept as the secondary study, with the same three methods, for two reasons:

* **Protocol B ran there.** With six separate Spacetime Gaussians models Protocol B was not defined at 300 frames (decision 7). With one model it is, so this reason has gone (sub-point 2b).
* **It is cheap**, and it is the first thing a smoke test exercises.

Its limits: no published number is comparable with it, and the first 1.67 seconds of a scene may not be representative of the whole (the flame of `flame_salmon_1`, for instance). Decision 8 is a proposal that addresses the second point.

### Spacetime Gaussians at 300 frames: one model (decided 2026-10-13)

**What was decided.** One `ours_full` model per scene, trained on the whole 300-frame window (`--duration 300`), instead of the six independent 50-frame models of the paper, in two variants.

**Why.** The smoke test of 2026-10-09 put Protocol A at about 100 hours of an L4 for the six scenes (a lower bound), 73 of them for Spacetime Gaussians: 36 models per variant. That is more than the GPU time available, before any Protocol B.

| Plan for the 300-frame window | 4DGaussians + 4DGS native-4D | Spacetime Gaussians | Total, L4 hours |
|---|---|---|---|
| Six blocks, `ours_lite` and `ours_full` (the plan until now) | 27 | 73 | 100 |
| Six blocks, `ours_full` only | 27 | 40 | 67 |
| **One model, `ours_full` (decided)** | 27 | 12 | 39 |

All are extrapolations from short runs on one scene, lower bounds, and exclude the preparation of the data. The 12 hours assume 30 000 steps at the 0.12 s per step measured on a 50-frame model, made 1.3 times slower (the ratio that the paper's own timings give between its 300-frame and its 50-frame models: 3.7 s per frame for 10 000 steps against 20 s per frame for six runs of 12 000), plus the evaluation of 300 views at every sample, which is the same in the two layouts.

**It is a configuration the method supports, not the one its results come from.**

* The paper says so: "Our method also supports using a single model to represent more frames" (supplementary, *Longer Video Sequence*), and tries it on one scene. On `flame_salmon`, one 300-frame model at 10 000 steps gives 29.17 dB PSNR, 0.068 LPIPS and 216 MB, against 29.48 dB, 0.063 and 300 MB for six 50-frame models at 12 000 steps each. The table does not name the variant; its 50-frame row is the `ours_full` row of the per-scene tables (the `ours_lite` one is 28.67 dB), so both rows are the full model, with AlexNet LPIPS.
* In the code nothing ties the method to 50 frames: `--duration` is a command-line value, the reader normalises time to the window, and the point cloud and the held-out camera follow it. **No upstream code is changed.**
* The released hyper-parameters are tuned for 50 frames. The author: "hyperparameter is for 50 frames duration" (issue [#56](https://github.com/oppo-us-research/SpacetimeGaussians/issues/56)); "we didn't optimize the training pipeline for 300 frames", with the advice that six 50-frame sequences should give the best result (issue [#66](https://github.com/oppo-us-research/SpacetimeGaussians/issues/66)). Users report blurred moving parts at 300 frames with the default configs (issues [#84](https://github.com/oppo-us-research/SpacetimeGaussians/issues/84) on N3DV and [#74](https://github.com/oppo-us-research/SpacetimeGaussians/issues/74) on another dataset), without numbers. The author's explanation in #84: points of the first and of the last frames overlap in space and their opacity is averaged.
* No configuration for 300 frames is released, and the upstream repository has no branch or pull request about it. Two forks set `duration: 300` on N3DV (`raikuma`, `riotofbug`); neither publishes a result, and both rewrote the image loading to fit in memory.

**What is given up, and what is gained.**

* **The comparison with the paper's headline numbers** (32.05 dB full, 31.59 dB lite) does not apply to this row: those come from six models. One published figure remains, 29.17 dB on `flame_salmon`. For 4DGaussians and 4DGS native-4D nothing changes: 300 frames is their official setting.
* **The `ours_lite` row** (decision 3).
* **Gained: Protocol B on the main window** (decision 7), and a like-for-like comparison: one model per method, where the six-block layout summed the cost of six.

**The budget.** No official budget exists for this configuration. The run keeps the method's 30 000 steps and is read twice: at the end, and at 10 000 steps, the step count of the paper's 300-frame model, which is on the sampling grid (`paper_long_model_iteration` in the JSON). The per-scene `test_iteration` of the official configs is still recorded, but it was chosen for 50-frame models.

**Memory.** Upstream loads every training image onto the GPU as float32: 16 MB each at 1352×1014, about 17 GB for 50 frames (21.1 GB of VRAM were measured), about 100 GB for 300.

* **Chosen: the two options upstream provides for this** (README, 9 June 2024; issues #2, #52, #62): `--data_device cpu --gtisint8 1`. The images stay in host memory as 8-bit integers, about 24 GB for 300 frames of 19 training cameras. It is lossless for 8-bit frames (the round trip through float32 was checked on all 256 values), and the same images reach the loss in the same order. The notebook also raises the limit of open files for the training process, as the author indicates (issue #31).
* **Found in the pilot run: upstream keeps a second, decoded copy of every frame.** The reader opens each frame as a PIL image; building the training tensor decodes it, and the decoded copy stays alive until the scene is built. At 300 frames that is about 31 GB more, and the first attempt was killed at 57 GB on a 62 GB machine. The notebook's monitor code (not upstream's files) closes each decoded copy as soon as its tensor exists, for long models only; the tensors, and so the training data, are unchanged. With it the images take 24.5 GB. Recorded in [DISCLOSURES_MULTIVIEW.md](DISCLOSURES_MULTIVIEW.md) §6.
* **Fallback, only if the first cannot be made to work at all**: read the frames from disk at every step. That is a change to upstream's image loading, the second change to upstream code in the study, and would be recorded in [DISCLOSURES_MULTIVIEW.md](DISCLOSURES_MULTIVIEW.md) §6. Not implemented.
* **What it changes in the measurements, in either case:** the method's peak VRAM no longer includes the training images, so it is not comparable with the 21.1 GB of the smoke test (the other two methods already keep their images off the GPU); and its training time includes moving two images to the GPU at every step.

**Condition: a pilot run.** Before the six scenes, one run of `ours_full` on `flame_salmon_1`, the only scene with a published single-model figure, read at 10 000 and at 30 000 steps. If it is far from 29.17 dB, shows the blur the issues describe, or cannot be made to fit in memory, the fallback is the paper's layout for `ours_full` alone (six blocks, 67 hours in the table above), which leaves decision 7 open again.

**The pilot run (2026-10-13), accepted on 2026-10-14.** One L4, upstream's hyper-parameters, 30 000 steps, 300 test views:

| | Pilot | Paper, one 300-frame model (10K steps) | Paper, six 50-frame models |
|---|---|---|---|
| PSNR at 10 000 steps | 28.82 dB | 29.17 dB | — |
| PSNR at 30 000 steps | 28.65 dB (best 28.87, at 24 000) | — | 29.48 dB |
| LPIPS (AlexNet), end of run | 0.070 | 0.068 | 0.063 |
| Model size | 75 MB | 216 MB | 300 MB |
| Training time | 97 min (31.6 min to 10 000 steps) | — | — |
| Peak VRAM | 5.2 GB | — | — |

* Upstream's own `test.py`, run on the final model, gives the same PSNR, SSIM and LPIPS as the monitor (28.6467 dB), so the gap is not in the way this project measures.
* The curve is flat after densification ends (28.5–28.9 dB from 9 000 steps on), and quality is even over the sequence: the mean PSNR of each 50-frame stretch is between 28.58 and 28.71 dB.
* Blur: on the rendered held-out view the person, the pan and the fish are sharp; the fast-moving torch and hand are slightly blurred, and the outdoor background seen through the windows is softer than in the ground truth.
* The gap of 0.35 dB at 10 000 steps has not been attributed. The per-frame COLMAP runs on frames already halved, where upstream runs it at full resolution (METHODOLOGY_MULTIVIEW §5.3); the paper does not give the hyper-parameters of its own 300-frame model.

**Accepted** by the study owner on 2026-10-14: the results are comparable with the paper's and the blur is limited, so the six scenes are run this way.

**Sub-point (2a): the hyper-parameters of the long model. Decided 2026-10-14: upstream's, unchanged**, to stay consistent with the repository's code; no tuning by this project. That was the default: which is what the two forks did and the most likely reading of the paper's experiment. The alternative is the author's advice for 300 frames in issue #66: a narrower initial temporal extent (`trbfslinit` 4, against 0) and the initial points of one frame in two or four (`preprocesspoints` 14 or 15). The reason behind it: time is normalised to the window, so the default initial extent of a Gaussian spans 50 frames in a 50-frame model and all 300 in a long one. No result is published for either choice. The pilot, with upstream's values, was accepted, so the alternative is not tried.

**Open sub-point (2b): the 50-frame study.** It existed for Protocol B, which no longer needs it. Default: not run. It remains available (`--set NUM_FRAMES=50`), at about 32 L4 hours for the three methods.

**The six-block layout** stays in the code and is what `STG_BLOCK_FRAMES = 50` (the default) does: quality is the mean over the 300 test images, training time, steps, images seen and storage are summed over the six models, peak VRAM is their maximum.

### How it is implemented

* Notebooks 05 and 06 take the window from `NUM_FRAMES`; runs go to `<scene>_f300_…` or `<scene>_f50_…` folders.
* Notebook 07 takes the length of one model from `STG_BLOCK_FRAMES`. With `--set STG_BLOCK_FRAMES=300` the window is one model: an ordinary run with `--duration 300`, in a folder tagged `_block300`, with `stg_long_model`, `stg_memory_args` and `paper_long_model_iteration` in its JSON. With the default of 50 it trains in blocks whenever `NUM_FRAMES` is above 50, keeps each block's JSON under `<run>/blocks/block_<k>/` and merges them into one benchmark JSON; an interrupted scene resumes at the first unfinished block.
* The analysis keeps the two windows apart: `GS_STUDY=n3dv` reads the 300-frame runs and writes `results/n3dv/analysis/`; `GS_STUDY=n3dv_f50` reads the 50-frame runs and writes `results/n3dv/analysis_f50/`.

---

## 3. Which Spacetime Gaussians model

**Where:** cell 0.1 of notebook 07, the variable `STG_MODEL`.

**Decided 2026-10-13: only `ours_full` is run, as one model per scene (decision 2).** It is the method as its authors present it, and the variant of the only published single-model figure. What is lost is the row that was comparable with the other two methods, neither of which has a neural colour decoder: the reader can no longer see how much of the result is the decoder. The sub-point 3a (the threshold for falling back on `ours_lite`) lapses.

*The rest of this section is the choice of 2026-10-02, kept for its reasoning.* **Then decided: both released variants are benchmarked, as two rows of the results. If running both costs too much, only `ours_lite` is run.**

### The two released models

The authors release two, with separate configs (`configs/n3d_lite/`, `configs/n3d_full/`) and separate rasterizers. They differ in how the Gaussians carry colour:

* **`ours_lite`** — each Gaussian holds an RGB colour directly.
* **`ours_full`** — each Gaussian holds a 9-number feature; the rasterizer produces a feature image and a small neural network (an MLP, `rgbdecoder`) turns it into RGB, using the view direction and the time.

In the paper's own table (Appendix B, Table 6) the full model is 0.46 dB better in PSNR (32.05 against 31.59), slightly better in LPIPS (0.044 against 0.047), twice as large (200 MB against 103 MB) and half as fast to render (140 FPS against 310).

### Why both

* **`ours_full` is the method as its authors present it**: the headline row of the paper.
* **`ours_lite` is the homogeneous comparison**: neither of the other two methods has a neural colour decoder. The authors themselves say the MLP "mainly compensates for view-dependent appearance changes" and that even subtle colour mismatches move the PSNR (issue [#119](https://github.com/oppo-us-research/SpacetimeGaussians/issues/119)).
* With both rows, a reader can see how much of the method's result is the spacetime representation and how much is the decoder.

### What it costs

One more full loop of notebook 07, the most expensive notebook. Two details:

* **The per-frame COLMAP stage is shared between the variants only if the scene data is kept.** By default a finished scene frees its frames and its COLMAP models (`DELETE_FRAMES_AFTER_TRAIN = True`), so the second variant would rebuild all of them. To reuse them, run the first variant with `--set DELETE_FRAMES_AFTER_TRAIN=false`, disk permitting. An earlier version of this page said the stage was "cached and shared" without this condition.
* **The only published timing** is "The training time for a 50-frame sequence is 40-60 minutes on a single NVIDIA A6000 GPU" (the paper, implementation details), without saying for which variant. At 300 frames a variant is 6 blocks × 6 scenes = 36 models, i.e. 24–36 hours on that card. For comparison, 4DGaussians reports 40 minutes per scene (Table 3, on an RTX 3090): about 4 hours for the six scenes.

### The fallback

If both are too expensive, `ours_lite` alone. The comparison with the paper survives, because the paper has a row for it (31.59 dB). What is lost is the paper's headline number.

**Open sub-point (3a): the threshold.** No number has been fixed for "too expensive". It will be set once at least one scene has been run with `ours_full`, so that the cost of the second variant is a measurement and not an extrapolation; the smoke test gives a first figure ([how](#the-smoke-test)). An intermediate option exists: both variants on the 50-frame study, one on the 300-frame one.

### How it is implemented

`STG_MODEL` defaults to `ours_lite`. `ours_full` runs go to their own folders (`<scene>_f300_iters30000_full`), `stg_model` is recorded in every JSON, and the analysis reports the two variants as two methods; a variant that was not run is left out of the figures.

---

## 4. Which GPU

**Where:** not in the code — it is what you select when you start the machine. See also the [running notes in the README](../README.md#running-on-a-cloud-gpu-over-ssh).

**Decided 2026-10-14: one L4 machine for the whole study** — lightning.ai `g6.4xlarge`, NVIDIA L4 with 24 GB, 16 vCPUs, 62 GB of host memory, 1.68 credits per hour — on the Studio where the smoke and pilot runs were made, whose software (Python 3.12.11, PyTorch 2.8.0 built for CUDA 12.8) is the one the notebooks were tested on. The reasons are in the update at the end of this section. It was first open, to be chosen from the smoke test.

### Why this is a decision and not a detail

Two of the monitored metrics, **training time** and **peak VRAM**, are not properties of the method but of the pair *method + card*. Therefore:

* **every run must use the same GPU type**, including any rerun of a single scene;
* the benchmark JSON **does not record** which card produced a number, so it has to be written down in the documents;
* **one run at a time** on the GPU, because VRAM is measured on the whole device (by polling `nvidia-smi`).

> If two methods are trained on two different GPUs, their training times cannot be compared, and the "quality per unit of cost" question that Protocol B exists to answer has no answer. **Mixing GPU types means rerunning.**

### The options

| GPU | Pros | Cons |
|---|---|---|
| **T4** (16 GB) | The card of the monocular study. Cheapest per hour. | The slowest. Spacetime Gaussians needs `--gtisint8 1` to fit (below). The "continuity" with the monocular study is partly illusory: dataset, resolution and window differ, and so does the machine around the GPU. |
| **L4** (24 GB) | Good speed/price balance; fits Spacetime Gaussians as its README requires. | Times are not comparable with the monocular study. |
| **L40S** (48 GB), **RTX PRO 6000** | Faster, and memory to spare. | Two to three times the hourly price of an L4; same incomparability. |
| **A100** (40/80 GB) | The fastest. | Pays for memory that may not be needed: in the monocular study no run exceeded 5.1 GB of VRAM. |

These are the single-GPU machine types the provider's command-line tool lists (checked 2026-10-09); an A10G, named in an earlier version of this table, is not among them.

**Memory.** Spacetime Gaussians' README states: "You need 24GB GPU memory to train on the Neural 3D Dataset", because "training images are loaded into GPU memory". Its code has an option that holds them as 8-bit integers instead of floats (`gtisint8`, `thirdparty/gaussian_splatting/arguments/__init__.py:147`; it is not mentioned in the README), which is lossless for 8-bit PNG frames. On a 16 GB card it is required (`--set EXTRA_TRAIN_ARGS="--gtisint8 1"`); on a 24 GB card it should not be. Whether 24 GB is enough for `ours_full`, and for the other two methods at 300 frames, is to be measured.

### What can honestly be said about cost today

No estimate of GPU hours is given here: nothing has run yet, and the published figures come from other cards.

| Method | Published training time on N3DV | Conditions |
|---|---|---|
| 4DGaussians | 40 min per scene | 300 frames, 3 000 + 14 000 steps, RTX 3090 (paper, Table 3 and §5.1) |
| Spacetime Gaussians | 40–60 min per 50-frame model | NVIDIA A6000 (paper, implementation details); variant not stated |
| 4DGS native-4D | not reported | — |

### The smoke test

A smoke test is an ordinary Protocol A run of one scene, stopped after a few thousand steps and written to its own folder so that it can never be read as a result:

```bash
python3 scripts/run_benchmark.py notebooks/05_4dgaussians_wu_n3dv.ipynb \
    --set RUN_MODE=single --set SCENE=sear_steak --set NUM_FRAMES=50 \
    --set MAX_ITERATIONS=2000 --set EVAL_EVERY_N_ITERS=500 \
    --set ROOT_NAME=dgs-smoke --set STORAGE_MODE=local
```

What to run, on the GPU type being considered:

1. the three notebooks at `NUM_FRAMES=50`, notebook 07 once per variant;
2. notebooks 05 and 06 again at `NUM_FRAMES=300`: their step count does not change with the window, but data loading and the evaluation of 300 test views do, and neither extrapolates from 50 frames;
3. Spacetime Gaussians at 300 frames does **not** need its own smoke run: it is six times the 50-frame one, COLMAP included.

Then `python3 scripts/estimate_gpu_hours.py <workdir>/bench_out/dgs-smoke` prints what was measured (seconds per step, seconds per evaluation, peak VRAM, preparation time, disk per scene) and the hours the full study would take, per method and window.

**How far to trust it.** The training hours are a lower bound: a short run stops while the number of Gaussians is still growing (densification runs until step 9 000 for Spacetime Gaussians, 10 000 for 4DGaussians, 15 000 for 4DGS native-4D), and a step gets slower as they grow. A single complete run of the cheapest method is the way to see by how much.

**Recommendation:** a 24 GB card, stated wherever the results are quoted, confirmed by the smoke test and by the budget available.

### Update of 2026-10-14: the card is the L4; the open question is the machine around it

The smoke test and the pilot runs were made on an L4 (lightning.ai `g6.4xlarge`: 16 vCPUs, 62 GB of host memory, 1.68 credits per hour). They measured peaks of 4.2 GB of VRAM for 4DGaussians, 5.2 GB for Spacetime Gaussians and 3.0 GB for 4DGS native-4D (the last from a 2 000-step smoke run, before its densification ends). Two consequences:

* **A 16 GB card would hold the models, but not save credits.** The T4 machines have 16 or 31 GB of host memory, against the about 24.5 GB of images Spacetime Gaussians holds in it (decision 2), and a T4 has about a quarter of an L4's arithmetic throughput. At 1.04 credits per hour a T4 saves money only if it is less than 1.6 times slower; that was not measured, and is not expected.
* **The same L4 is offered on a cheaper machine**: `g2-standard-8` on the provider's GCP cluster, 8 vCPUs and 31 GB of host memory, 0.79 credits per hour. Its host memory is enough for 4DGaussians and 4DGS native-4D, which read their images from disk, and not for Spacetime Gaussians.

**Proposed by the study owner (2026-10-14): the cheaper machine for 4DGaussians and 4DGS native-4D, the 62 GB one for Spacetime Gaussians, and every method's host memory reported.** The GPU is the same model in both, so quality and peak VRAM are unaffected; host memory that a method does not use does not change its run. What does differ is the rest of the host: 8 vCPUs instead of 16, another processor and another cloud provider. Those can change the training time a little, through the processes that read and decode the training images (16 for 4DGaussians, 12 for 4DGS native-4D), although at the measured speeds the two methods need 11–14 images a second, well within 8 cores. The notebooks now record the peak host memory of every run (`peak_host_ram_mb_pss`, the proportional set size of the training process and its workers, so that memory shared by forked workers is counted once).

* **Condition:** a calibration run before adopting it: the same short run of one method on both machines, to measure the difference in seconds per step. If it is within a few percent it is declared next to the times; if not, all three methods stay on the 62 GB machine.
* **Saving:** about 0.89 credits per hour on the two methods' share of Protocol A, about 27 hours: roughly 25 credits.
* **What it needs:** a second Studio on the GCP cluster (a Studio runs on one cluster), with its own copy of the environment and of the two methods' prepared scenes.

**Interruptible (decided 2026-10-14).** The same `g6.4xlarge` is offered as an interruptible machine at 0.97 credits per hour instead of 1.68 (prices read from the provider's API on 2026-10-14): the provider may take it back during a run. It is the same machine type, GPU and software, so a run made on it measures the same thing as one made on the regular machine, and the choice can be changed during the study without affecting the runs already made. What an interruption costs is the run under way: none of the three repositories resumes by itself, so an interrupted run is started again from its first step. The driver removes what the unfinished attempt left in the model folder and records the attempt number in the JSON (`attempt`), so a retried run says so; its time and memory are those of the attempt that finished. A partial run is never resumed, because a resumed run would not have a single, comparable training time. If interruptions turn out to be frequent, the study moves to the regular machine. The saving, if no run is interrupted, is about 0.71 credits per hour, about 35 credits over Protocol A.

**What the attempt of 2026-10-14 found: the software differs, not only the machine.** A Studio created that day on the GCP cluster came with Python 3.14 and PyTorch 2.14 built for CUDA 13.0, while the Studio of the smoke and pilot runs has Python 3.12 and PyTorch 2.8 built for CUDA 12.8. A Studio has one conda environment and cannot create another, and PyTorch 2.8 has no build for Python 3.14, so the older stack cannot be installed there. A timing comparison between the two would measure the software as well as the machine, so it was stopped before installing anything (about 0.3 credits spent).

Two consequences:

* **The cheaper machine is not usable as proposed**: the methods would run on a different PyTorch and CUDA from the third, which is a larger difference than the host, and the notebooks' CUDA builds (and `mmcv` for Spacetime Gaussians) have only been tested on the older stack.
* **The same holds for any new Studio, on any cluster**: Studios are created from the current image. The whole study should run on the existing Studio, whose environment is the one tested, and the versions should be stated with the results (Python 3.12.11, PyTorch 2.8.0+cu128).

---

## 6. The Protocol A budget

**Where:** `MAX_ITERATIONS` in cell 0.1 of the three notebooks.

**Decided 2026-10-02: each method runs for the number of steps its authors use on N3DV. There is no longer a step count common to the methods.**

### The official budgets (re-read in the repositories on 2026-10-02)

| Method | Official N3DV schedule | Batch (views per step) | Images seen | Densification stops at |
|---|---|---|---|---|
| 4DGaussians | 3 000 coarse + **14 000** fine, on every scene (`arguments/dynerf/default.py`; the per-scene files change only the batch) | 4 on `coffee_martini` and `flame_salmon_1`, 2 on the other four | 68 000 or 34 000 | 10 000 |
| 4DGS native-4D | **30 000**, on every scene (`configs/dynerf/<scene>.yaml`) | 4 | 120 000 | 15 000 |
| Spacetime Gaussians | **30 000** (the default of `arguments/__init__.py`; the N3DV configs do not set it) | 2 | 60 000 per model, 360 000 for the six models of a scene | 9 000 |

### Why

The monocular study gave every method 30 000 steps, and its own results showed that a step is not a common unit of work: the methods use different batch sizes, so the same number of steps is a very different amount of training ([METHODOLOGY.md](METHODOLOGY.md) §3.5, [RESULTS.md](RESULTS.md) §4). On N3DV a uniform 30 000 would also run 4DGaussians at nearly twice its official budget (17 000). Running each method as its authors do gives the number its authors would report, which is what the comparison with the papers needs.

### What is given up

* **The "at equal steps" table.** The step column now differs: 17 000, 30 000, 30 000. The comparison across methods is on images seen and on time, which the analysis already uses as budget axes. The images seen differ too, by up to a factor of 3.5 (34 000 against 120 000): that is the methods' own tuning, and it is declared, not removed.
* **It can be recovered for 4DGaussians alone**, by rerunning notebook 05 with `--set MAX_ITERATIONS=27000`. Its learning-rate schedules are fixed in steps (`position_lr_max_steps = 20 000`, `arguments/__init__.py:119`; `scene/gaussian_model.py:185–196`), so the longer run passes through the same states as the official one up to step 14 000.

### Spacetime Gaussians: two readings of one run

The official flow trains 30 000 steps and then evaluates **one snapshot per scene**, set by `test_iteration` in the scene's config. It is **not the same on every scene**:

| Scene | `test_iteration` (both `n3d_lite` and `n3d_full`) |
|---|---|
| `cook_spinach`, `cut_roasted_beef`, `flame_steak`, `sear_steak` | 25 000 |
| `coffee_martini` | 10 000 |
| `flame_salmon_1` | 12 000 |

An earlier version of this page said 25 000 for all six. The two scenes with an earlier snapshot are also the two whose configs set `densify: 2`.

**Decided:** train 30 000 and report both readings — the end of the run, and the official snapshot of each scene, which is the one to set next to the paper. The snapshot costs nothing: all three values fall on the sampling grid, and each run records its own (`official_test_iteration`). The analysis writes both (`table_official_readout.csv`).

### Sampling: about 30 points per run

With budgets that differ, sampling every 1 000 steps would give the methods curves of different resolution. Each notebook now samples so that a run gives about 30 points:

| Method | Interval | Samples |
|---|---|---|
| 4DGaussians | every 500 fine steps | 28, plus the baseline one (the coarse stage is not sampled, as in the monocular study) |
| 4DGS native-4D | every 1 000 steps | 30, plus the baseline one |
| Spacetime Gaussians | every 1 000 steps | 30, plus the baseline one, per model |

Each sample evaluates the whole test split, 300 views in the main study. That time is excluded from the training time, but it is GPU time that is paid for; the smoke test measures it.

### What this means for Protocol B

**The target calibration is unchanged.** The rule is `target(scene) = 1.05 × max over methods (minimum eval L1 on that method's Protocol A curve)` ([PROTOCOL_B_CALIBRATION.md](PROTOCOL_B_CALIBRATION.md)). It never assumed equal budgets; it needs every method to have actually reached the minimum it is credited with, which holds for a curve of any length. The bar is now "the worst of the methods' bests, as their authors run them".

**For Spacetime Gaussians the minimum is taken over the whole 30 000-step curve**, not over the curve cut at the official snapshot. On the two scenes with an early snapshot the two can differ; taking the whole curve is the rule already applied to the other methods ("the minimum of the curve"), and it can be revisited when the curves exist.

**Protocol B itself does not change.** It stops when the target is reached, its safety cap (60 000 steps) is above every official budget, and the schedules of the three methods are fixed in steps, so a Protocol B run follows the same trajectory as the Protocol A run until it stops.

---

## 7. Protocol B on the 300-frame window

**Where:** notebook 07, which refuses a Protocol B run in blocks; the Protocol B targets in cell 0.1 of the three notebooks.

**Settled on 2026-10-13 by decision 2.** Spacetime Gaussians is one model on the 300-frame window, so "the first time the target is reached" is defined for it as for the other two, and Protocol B runs on the main window with no special rule. The targets are calibrated, as always, on the Protocol A curves of the configurations actually run — for Spacetime Gaussians, the single model. If the pilot run of decision 2 fails and the method goes back to six blocks, this decision is open again, and what follows is the analysis to start from.

### The problem

Protocol B stops a run "the first time the target is reached". At 300 frames Spacetime Gaussians is six independent models, each trained on its own 50 frames: there is no single run whose first crossing can be read. Today Protocol B is therefore run on the 50-frame window only, where the method is one model.

### Option A — Protocol B on the 50-frame window only (implemented)

* **Pros:** defined in the same way for all three methods; nothing to add.
* **Cons:** the main study has no Protocol B. The 50-frame targets say nothing about the full sequence.

### Option B — at 300 frames, with Spacetime Gaussians judged on its worst block

Proposed by the study owner (2026-10-02). The target of a scene is calibrated using, for Spacetime Gaussians, the **worst of its six models** (the largest of the six curve minima), so that every block can reach it. Each block then runs to the target.

* **Pros:** Protocol B on the main window, for all three methods.
* **What has to be defined, and is not yet:**
  * **the cost of the scene.** Six models are needed to render the sequence, so the natural definition is the *sum* of the six first-crossing times (and of the six storages), with VRAM the maximum — the same rule as the Protocol A merge;
  * **what "reaching the target" means for the other two methods.** Their L1 is a mean over 300 views. Spacetime Gaussians would have to reach the target on *each* 50-view block, which is a stricter condition than reaching it on average: a method that is good on five blocks and slow on one is charged for the slow one.
* **The hope behind the proposal** is that the six models converge quickly and that, on every scene, another method is the one that sets the bar, so that the asymmetry never binds. That can be checked on the Protocol A curves before any Protocol B run: if Spacetime Gaussians' worst block is never the binding minimum, the problem does not arise.
* **Cost:** new code in notebook 07 (Protocol B per block, and the merge of six first crossings), and a Protocol B loop at 300 frames for notebooks 05 and 06.

### Option C — no Protocol B run at 300 frames: read the crossing on the Protocol A curves

The Protocol A curves already contain "the first sample at which the target is met". For Spacetime Gaussians the merged curve is the mean over the six blocks at equal steps.

* **Pros:** no GPU time and no new training code; the same rule for all three.
* **Cons:** the resolution is the Protocol A grid (500 or 1 000 steps), far coarser than the 30-second sampling of a real Protocol B run, and for Spacetime Gaussians it assumes the six blocks are stopped at the same step.

**Current default:** A. **Recommendation:** look at the 300-frame Protocol A curves first; C is the cheap way to see whether B is worth its code.

---

## 8. A temporally subsampled window

**Where:** nowhere yet. It would be a new knob in cell 0.1 of the three notebooks.

**Decided 2026-10-13: not run** (option A below). The frames of the study are consecutive, at the native 30 fps. Proposed on 2026-10-02 by the project's collaborators.

### The idea

Instead of the first 50 consecutive frames, take **one frame in six**: frames 0, 6, 12, … 294. That is still 50 frames, so it is still one Spacetime Gaussians block and costs what the 50-frame study costs, but it spans the whole 10 seconds, at 5 fps instead of 30. It asks how the methods cope with a lower temporal resolution.

### What it would and would not solve

* **It makes the short window representative of the whole scene.** The first 50 frames are 1.67 seconds; one frame in six covers events anywhere in the sequence.
* **It is not needed to cover the whole sequence**: the main study already does, with all 300 frames, and Spacetime Gaussians is not limited to 50 frames (it uses six models). The subsampled window is a different experiment, not a substitute for the main one.
* **Its results are not comparable with any paper.**

### The risk is temporal, not spatial

Every instant keeps all its cameras, so the multi-view (spatial) consistency of each frame is untouched. What changes is the motion between consecutive training frames, which is six times larger:

* **4DGaussians** encodes time in a grid whose official N3DV resolution is 150 steps for 300 frames (`resolution: [64, 64, 64, 150]` in `arguments/dynerf/default.py`). Fifty samples over the same span leave most of that grid unobserved.
* **4DGS native-4D** would see the same 10-second duration with six times fewer observations per unit of time.
* **Spacetime Gaussians** models each Gaussian's motion with a polynomial over one block. A block would then span 10 seconds instead of 1.67. Its authors did try a long span once: on `flame_salmon` they trained a single model on all 300 frames and report 29.17 dB PSNR and 0.068 LPIPS, against 29.48 dB and 0.063 for six 50-frame models, with a smaller total size (216 MB against 300 MB) and less training time per frame (the paper's supplementary, section *Longer Video Sequence*). That model saw all 300 frames, though, not one in six.

Whether the methods degrade gracefully is exactly what the experiment would measure. A large loss of quality is a possible and legitimate outcome.

### What it needs

A `FRAME_STRIDE` knob, and four places that honour it: the frame extraction, and the three per-method preparations (the reader constants patched in notebook 05, the frame times written by notebook 06, the per-frame COLMAP folders and start frame of notebook 07). Run folders and JSON must carry the stride, as they carry the window, and the analysis needs a study for it. Roughly a day of work including the checks; in GPU time, one more loop of each notebook at the cost of the 50-frame study.

A possible extension, not costed: the frames that were skipped are available as a test of **temporal interpolation** (rendering instants the model never saw). All three methods are continuous in time, so it is possible in principle; it needs more code than the stride itself.

### Options

* **A — do not run it** (today's state).
* **B — add it as a third study**, next to the 300-frame and the contiguous 50-frame ones.
* **C — let it replace the contiguous 50-frame study.** Protocol B would then run on a window that is representative of the whole scene, at the same cost.

**Decided:** A.

---

## 11. The unsynchronised camera of `coffee_martini`

**Where:** nowhere: no notebook excludes a camera.

**Decided 2026-10-15: `cam13` of `coffee_martini` is used as released, by all three methods.**

**The problem.** The dataset's README says the released cameras are synchronised, but `cam13` of `coffee_martini` is visibly out of step with the others (dataset issue [facebookresearch/Neural_3D_Video#5](https://github.com/facebookresearch/Neural_3D_Video/issues/5), still open). There the maintainer advises: "Before the issue being sorted out specifically for the coffee_martini scene, please simply exclude this camera and its pose in the sorted index order." Some methods do (the issue that raised it with Spacetime Gaussians cites MixVoxels and K-Planes).

**What the three repositories do: they use it.** The Spacetime Gaussians authors confirm it ("Yes, we used cam13", "We trained our model as what nerual 3d dataset provided", issue [#105](https://github.com/oppo-us-research/SpacetimeGaussians/issues/105)). The N3DV readers of 4DGaussians (`scene/neural_3D_dataset_NDC.py`) and the converter of 4DGS native-4D (`scripts/n3v2blender.py`) exclude no camera but the held-out one.

**Why as released.** It is what produced the published numbers the study compares with, and the same data reaches the three methods. Excluding it would be a fairer input, but one no paper of the three used. Its effect, if any, is limited to one scene and is the same for the three methods; it is declared next to the results.

---

## 12. Protocol B read on the Protocol A curves

**Where:** the analysis (to be written) and the monitor's per-sample cost ([METHODOLOGY_MULTIVIEW.md](METHODOLOGY_MULTIVIEW.md) §3, implemented).

**Proposed 2026-12-02** by the study owner; to be confirmed with the project's collaborators before the Protocol B runs.

**The idea.** A Protocol B run is the Protocol A run stopped earlier: the schedules of the three methods are fixed in steps, so the two follow the same trajectory until the stop (§6). The first time a method reaches the target can therefore be read on its Protocol A curve, interpolating between the two samples around it, and its cost read at that point, with no Protocol B training at all. This is option C of decision 7, which was set aside in October for the coarseness of the grid.

**How well it works, measured on the monocular study**, where both protocols were run: for 23 method–scene pairs, the training time to the target read on the Protocol A curve (linear interpolation of the evaluation L1 between samples, 1 000 steps apart) against the first crossing of the real Protocol B run (sampled every 30 s):

| | Median error | Within ±15% | Largest |
|---|---|---|---|
| interpolated on the A curve | 7% | 20 of 23 | +55% (Deformable 3DGS, `bouncingballs`), +36% (`lego`), −20% (`hellwarrior`) |
| next A sample, no interpolation | 10% | 14 of 23 | +79% |

Part of the error is not the method of reading but the difference between two runs: the two runs of a pair are separate trainings, and a single Protocol B run has the same run-to-run spread. The multi-view grid is relatively finer than the monocular one: about 6–7% of the expected time to the target, against 8–20%.

**What it needs from the Protocol A runs**, and what is now recorded at every sample: time, images seen, peak VRAM and host memory up to the sample, and the model size measured on a snapshot of the model. These can only be recorded during the Protocol A runs: they are not recoverable afterwards.

**Cautions.** The method that sets a scene's target reaches it on the flat part of its curve, where little noise in the L1 moves the crossing a lot. The first study run shows how much: 4DGaussians on `sear_steak` (2026-12-02) has an evaluation L1 that moves by about ±10% from one sample to the next after 1 000 steps (0.0147 to 0.0184, no steady descent), and a target 5% above its own minimum is met by three isolated samples, never by two in a row. If 4DGaussians set a scene's target, the rule of two consecutive samples would never stop it, on its curve or in a real Protocol B run. How the target and the stopping rule treat a curve that does not settle is therefore part of this decision (a margin above the minimum, a rule on a moving average of the L1, or a single crossing); the rule of two consecutive samples below the target applies on the A curves as in Protocol B; and the reading is declared as such next to the results.

**The check.** A few real Protocol B runs, for example two scenes with the three methods (about 10–15 credits), evaluated densely where the Protocol A curves place the crossing and sparsely before it, compare the two readings in the multi-view setting.

**Cost.** No Protocol B training beyond the check: about 25–75 credits less than decision 10's options, which would leave room for repeated Protocol A runs (the run-to-run spread) or for the 50-frame study.


### Update of 2026-12-08: the options on the 300-frame Protocol A curves (draft, open)

**Decided meanwhile by the study owner (2026-12-05):** one real Protocol B run per method and scene (18 runs), with adaptive sampling (sparse far from the expected crossing, dense near it), next to the reading on the Protocol A curves.

**The targets.** With three methods, the binding minimum is set by a different method on different scenes ([PROTOCOL_B_CALIBRATION.md](PROTOCOL_B_CALIBRATION.md), 300-frame table): 4DGS native-4D on `coffee_martini` and `sear_steak`, 4DGaussians on `cook_spinach` and `flame_steak`, Spacetime Gaussians on `cut_roasted_beef` and `flame_salmon_1`. The concern raised above for 4DGaussians on `sear_steak` no longer binds there: 4DGS native-4D sets that target, 4% above 4DGaussians' own minimum. On the Protocol A curves every one of the 18 runs meets the target at every margin considered (5, 10, 15%), whichever stopping rule below is used.

**The stopping rule must be defined in training time or steps, not in consecutive checks.** On the Protocol A grid two consecutive samples are 500–1 000 steps apart (7–15 minutes late in a 4DGS native-4D run); in a Protocol B run two checks are 30 s apart, so "two consecutive hits" there is nearly a single crossing and gives little protection against a curve that oscillates over hundreds of steps. Options:

* **A — single crossing.** Stop at the first check below the target. Simple; most exposed to noise.
* **B — sustained crossing:** below the target at two checks at least N steps apart (for example the Protocol A spacing of each method: 500 for 4DGaussians, 1 000 for the others), with the reported time that of the first of the two. The same definition applies to the reading on the Protocol A curves, so the check runs compare like with like.
* **C — moving average** of the evaluation L1 over a fixed training window (for example the last 5 minutes). Smooths the oscillation, delays the stop.

**Cost (L4 at 1.68 credits/h, 18 runs).** A band from an optimistic model (stop at the first crossing + 1 min, dense checks from 0.8 x the expected crossing, 8 min of setup per run) to a pessimistic one (stop at the sustained crossing on the A grid, dense checks from 0.5 x the expected crossing, as the monocular check found errors up to +55%, 14 min of setup). Checks on a 50-view subset every 30 s of training, a 300-view confirmation at each subset hit and at the stop (decision 10, option B and the hybrid below):

| Margin | Credits, 18 runs | 4DGaussians | 4DGS native-4D | Spacetime Gaussians full |
|---|---|---|---|---|
| 5% | 23–44 | 6–8 | 11–26 | 6–10 |
| 10% | 19–29 | 5–7 | 9–15 | 5–8 |
| 15% | 17–28 | 5–6 | 9–14 | 4–7 |

With every check on all 300 views (decision 10, option A) the 5% margin and the sustained rule cost about 71 credits. 4DGS native-4D is about half of every total: on `coffee_martini` and `flame_salmon_1` it reaches the target on the flat part of its curve, after about 100 minutes of training at 5% (86 and 68 at 10%).

**4DGS native-4D keeps the Protocol A configuration**, primitive cap included (DISCLOSURES §10), so that its Protocol B run follows the trajectory of its Protocol A run until the stop. **`flame_steak`** does not affect Protocol B: every method crosses its target early there (6–9 minutes of training), before the drift of 4DGS native-4D and 4DGaussians (RESULTS_MULTIVIEW §2.4).

**Decided by the study owner, 2026-12-08:**

* **Target: margin 5%**, as in the monocular study: `target(scene) = 1.05 x max over methods (minimum eval L1)` on the 300-frame Protocol A curves ([PROTOCOL_B_CALIBRATION.md](PROTOCOL_B_CALIBRATION.md)).
* **Every check evaluates all 300 test views** (decision 10, option A), with **adaptive sampling**: checks are sparse while the run is far from the crossing predicted on its own Protocol A curve, every 2 minutes of training from 0.6 x that prediction (or as soon as the L1 comes within 10% of the target), so the prediction is corrected by the run's own measurements.
* **Stop: 2 of the last 3 checks at or below the target** (checks 2 minutes of training apart near the target). First decided as two consecutive checks; changed the same day after the pilot run (4DGaussians, `sear_steak`), whose evaluation L1 moved by about 7% between checks, more than the 5% margin: 0.01580 (hit), 0.01621, 0.01585 (hit), 0.01792 against a target of 0.016021, so two in a row never came in 25 minutes. "2 of 3" tolerates one unlucky check, and one check that falls on a scheduled opacity reset of Spacetime Gaussians. The reported time is the **first crossing**, found by an **ordered scan**: between checks the model state is copied to host memory every 30 s of training; at the stop, the copies kept just before the earliest hit of the three checks are evaluated in order on all 300 views, and the first one at or below the target is the crossing (to 30 s); if none is, that hit check is. Each restored copy must render as it did when it was kept, otherwise the first check of the confirming hits is used and the run says so. The model at the crossing is written with the method's own save routine.
* **Order and budget:** 4DGaussians and Spacetime Gaussians first (12 runs, about 13–19 credits), then 4DGS native-4D on the four scenes where it crosses early (about 5–10), then `coffee_martini` and `flame_salmon_1` within the credits left (about 9–21); if they do not fit, those two are read on the Protocol A curves and declared as such. A run that has not met its target after 2.5 x its predicted training time + 30 minutes stops (safety cap).
* What Protocol B measures is the time to **reach and hold for one check** the target quality, not to hold it to the end of a budget (DISCLOSURES).

**Measured 2026-12-09, the reading on the Protocol A curves against the real runs.** For the 17 Protocol B runs, the first crossing interpolated on the Protocol A curve of the same method and scene differs from the real one by a median 33%; 7 of 17 are within 25%, the largest differences are +203% (Spacetime Gaussians, `cut_roasted_beef`) and -59% (Spacetime Gaussians, `cook_spinach`, where opacity resets broke the episode). In the monocular study the median was 7%. The multi-view curves are flat and noisy near the targets, so a second training run crosses at a different time: the Protocol A curves alone would not have given the Protocol B times, and the real runs were needed.
---

## 10. How many views Protocol B evaluates

**Where:** `MAX_EVAL_VIEWS` and `EVAL_EVERY_N_MINUTES` (0.5 for Protocol B), in cell 0.1 of the three notebooks.

**Open (2026-10-14).** To be discussed with the project's collaborators before the Protocol B runs.

### The problem

Protocol B stops a run the first time the evaluation L1 meets the target, checked every 30 s of training ([METHODOLOGY_MULTIVIEW.md](METHODOLOGY_MULTIVIEW.md) §7). In the monocular study an evaluation was cheap. Here one evaluation renders and scores 300 views, and the pilot measured 60–70 s for it on an L4: every 30 s of training would cost about a minute of evaluation, so a Protocol B run would take about three times its training time. Over the three methods and six scenes that is an estimated 80 credits of GPU time, about what Protocol A costs.

### Options

* **A — all 300 views at every check** (implemented). The stopping rule is the one of Protocol A's curves. Cost: about 80 credits (estimate).
* **B — the stopping rule on a fixed subset, for example 50 views (one in six, spread over the whole sequence), and the full 300 views on the reported entry.** The check costs about 12 s; the estimate drops to about 35 credits. The subset would decide only *when* to stop, and the number reported would still be the mean over the 300 views. That needs code: today `MAX_EVAL_VIEWS` applies to every evaluation, so a full evaluation of the stopping point would have to be added. A run may stop a check earlier or later than it would on all views.
* **C — all 300 views, checked less often** (for example every 120 s). Same metric, coarser stopping time: the first crossing is known within 120 s of training instead of 30 s. Only a knob (`--set EVAL_EVERY_N_MINUTES=2`).

**Decided 2026-12-08: A, all 300 views at every check, made affordable by adaptive sampling and the ordered scan of decision 12** (sparse checks far from the target, few evaluations near it). B and its hybrid were not adopted: they would decide the stop on another set of views than the one the targets are calibrated on.

**Hybrid of B (2026-12-08, draft).** A 50-view subset can sit systematically above or below the 300-view mean the targets are calibrated on, and the Protocol A JSON keep no per-view values to measure that offset. The stop is therefore confirmed: when the subset meets the target, the full 300 views are evaluated, and the run stops only if they meet it too. It costs one full evaluation per subset hit (60–90 s). Like B, it needs new code in the generator of notebooks 05–07 (a subset for the check, a full evaluation on a hit) and new smoke checks; that work runs on a laptop or on the free CPU machine.

**Update of 2026-12-02: the price.** The interruptible L4 now costs 1.30 credits per hour (0.97 on 2026-10-14; it is a spot price and moves). Re-estimated with the same assumptions and a 15% margin: about 78–87 credits for A, 38–43 for C, 34–39 for B; Protocol A itself rises to about 75–86. With A, Protocol A and B together would leave little of the budget; B and C leave about 60. Decision 12 would make this decision concern only the few check runs.

---

## 9. LPIPS backend

**Where:** `LPIPS_BACKEND`, `LPIPS_NET` and `LPIPS_EXTRA_NETS` in cell 0.1 of the three notebooks.

**Decided 2026-10-09.** The rule set by the study owner: check whether the three methods compute the same metric with the same code; if all of them do, use that code; if not, import one LPIPS module and use it for all.

### What the check found

**All three repositories bundle the same LPIPS module.** `lpipsPyTorch/` (in Spacetime Gaussians, `thirdparty/gaussian_splatting/lpipsPyTorch/`) has the same four files in the three repositories — `__init__.py`, `modules/lpips.py`, `modules/networks.py`, `modules/utils.py` — with identical git blob hashes. It is the module of the original 3D Gaussian Splatting code base.

**They feed it in the same way.** 4DGaussians' `metrics.py` and Spacetime Gaussians' `test.py` both call `lpips(render, gt, net_type=...)` on images in [0, 1]. The module applies only the LPIPS scaling layer (`modules/networks.py`), with no conversion to [-1, 1]. 4DGS native-4D bundles the module but its training and evaluation code never calls it.

**They do not agree on the backbone.**

| | What its code computes | What its paper reports on N3DV |
|---|---|---|
| 4DGaussians | both: `LPIPS-vgg` and `LPIPS-alex` (`metrics.py:76–78`) | not stated |
| 4DGS native-4D | nothing (the module is bundled but not called) | AlexNet: "the LPIPS in the Plenoptic Video dataset and the D-NeRF dataset are computed using AlexNet and VGGNet respectively" |
| Spacetime Gaussians | both: `LPIPS` is AlexNet, `LPIPSVGG` is VGG (`test.py:136–137`) | AlexNet: in its Table 6, "no annotation means LPIPS_Alex"; the 4DGaussians value it quotes is marked as of unclear backbone |

### What was decided

* **The bundled module is used, in all three notebooks** (`LPIPS_BACKEND = "lpipsPyTorch"`), fed with images in [0, 1] as the repositories feed it. The condition of the rule is met: it is the same code in all three. This is also the backend of the monocular study, so the two studies now measure LPIPS in the same way.
* **Both backbones are recorded.** `lpips` is VGG, as in the monocular study; `lpips_alex` is AlexNet, and it is the number to set next to the N3DV figures of 4DGS native-4D and Spacetime Gaussians. The extra cost is one AlexNet pass per test view.
* The pip `lpips` package, which the notebooks used until now with inputs rescaled to [-1, 1], stays available as `--set LPIPS_BACKEND=lpips-pip`. **It gives a different number**: the same network, but on inputs in the range the original LPIPS expects. A run records which backend produced it (`lpips_backend`).

### What this changes in how the numbers are read

* Until this check the notebooks would have produced an LPIPS that no paper of the three reports on this dataset (VGG, on rescaled inputs).
* A published "LPIPS" on N3DV is not one quantity. Compare `lpips_alex` with 4DGS native-4D (0.055) and Spacetime Gaussians (0.044 full, 0.047 lite); for 4DGaussians (0.049) the backbone is not known, so neither field can be claimed to match it.
* The values of the 3D Gaussian Splatting family are computed on [0, 1] inputs, which is not how the LPIPS reference implementation is normally called. That is what the papers report, so it is what is reproduced here; it should not be compared with LPIPS values from outside this family of code.

---

## 1. Iteration budget of Dynamic 3D Gaussians

**Lapsed on 2026-10-02**, with the method. The question was whether to run it at its authors' schedule (10 000 steps on the first frame + 2 000 per later frame, 108 000 at 50 frames) or forced to the 30 000 steps of the others (about 408 per frame). The full write-up is in the history of this file (commit `39f6069` and earlier).

## 5. How to configure Dynamic 3D Gaussians on N3DV

**Lapsed on 2026-10-02**, with the method. The question was whether to give it segmentation masks estimated by this project, or the recipe the Spacetime Gaussians authors used for the only published N3DV result of that method (no masks, no floor loss, a higher learning rate for the scales; issue [#81](https://github.com/oppo-us-research/SpacetimeGaussians/issues/81) of their repository). The full write-up is in the history of this file.

---

## Dynamic 3D Gaussians: set aside (2026-10-02)

**Decided 2026-10-02: the method is set aside for now.** Notebook 04 and its entries in the analysis are no longer part of the study. Nothing about the method was measured by this project: the decision rests on published numbers and on what including it would have required.

### What the published numbers say

The only published result of Dynamic 3D Gaussians on N3DV was made by the Spacetime Gaussians authors, on their own protocol: 300 frames, 1352×1014, the first camera held out (their paper, Appendix B, Table 6; its caption says that FPS is measured at 1352×1014 and that the size is the total for 300 frames).

| Method | PSNR ↑ | LPIPS ↓ | Model size | FPS ↑ |
|---|---|---|---|---|
| Dynamic 3D Gaussians | 30.67 | 0.099 | 2772 MB | 460 |
| Spacetime Gaussians, lite | 31.59 | 0.047 | 103 MB | 310 |
| Spacetime Gaussians, full | 32.05 | 0.044 | 200 MB | 140 |

For context, the other two methods' own papers report, at the same resolution: 4DGaussians 31.15 dB, 0.049 LPIPS, 90 MB, 30 FPS (Table 3); 4DGS native-4D 32.01 dB, 0.055 LPIPS, 114 FPS (Table 1). These come from different papers and different GPUs, so the comparison is indicative.

* **Last in quality on both metrics.** 0.5–1.4 dB behind in PSNR, and about twice as bad in LPIPS (0.099 against 0.044–0.055), the widest gap in the table.
* **Model size out of scale.** 2.7 GB against 90–200 MB, 14–30 times larger, because it stores the position and rotation of every Gaussian for every frame.
* **The only column it wins is rendering speed.**
* **That number already comes from a tuned configuration.** The Spacetime Gaussians authors write that with the default hyper-parameters the rendering quality was "subpar", and that they tuned them for this dataset.
* **Uneven across scenes.** The per-scene values of the same runs, given in the Spacetime Gaussians paper's per-scene table and quoted by HiCoM (Table 6), are 32.97–33.68 dB on `cook_spinach`, `flame_steak` and `sear_steak`, but 26.49 on `coffee_martini` and 26.92 on `flame_salmon`.

### Why the rendering speed does not outweigh the rest

The judgement of the project: for its purpose, a fluid playback, a rendering speed above roughly 120 FPS is already more than enough, and the difference between 140 and 460 FPS is not perceptible on an ordinary display. The one advantage of the method is therefore not worth a clear loss of quality and a model more than ten times larger.

Two limits of this argument, stated so that it is not read as more than it is:

* **Rendering speed is not measured by this benchmark.** The monitor records quality, training time, steps, images seen, number of Gaussians, peak VRAM and model storage. The FPS figures above are the papers', each measured on its authors' hardware.
* **It is an argument about this method's advantage, not a claim that the remaining methods are all above 120 FPS.** 4DGaussians reports 30 FPS on N3DV in its own paper.

### What including it would have required

It was the method behind decisions 1 and 5, and the reason the main window could not be longer than 50 frames:

* 108 000 steps at 50 frames, 608 000 at 300;
* no official N3DV configuration, and no data-preparation code released by its authors;
* foreground/background masks that N3DV does not provide, to be either estimated by this project or replaced by another group's recipe;
* a Protocol B that would not have been comparable with the other methods, because stopping early truncates the sequence instead of producing a less converged model;
* a data conversion that was entirely this project's code and had never run on a GPU.

The title of the paper is *"Tracking by Persistent Dynamic View Synthesis"*: its goal is dense, physically consistent 3D tracking, and it accepts constraints that cost image quality to get it. This benchmark measures novel-view synthesis, so the method's strength would not have been measured, while its costs would.

### What "set aside" means

* The main comparison and the short-window one have the same three methods.
* Decisions 1 and 5 lapse; the 50-frame constraint on the main window disappears (decision 2).
* Notebook 04 is removed from the repository. It was never run; its text and code remain in the history of the branch.
* The method stays among the five studied by the project ([METHODOLOGY.md](METHODOLOGY.md) §1, [REFERENCES.md](REFERENCES.md)).

**What the data cannot rule out:** with a different configuration, or on a short window, it might come closer to the others on the simpler scenes. No published number suggests it would overtake them in quality.

---

## How the decisions interact

* **The order in which the open ones are taken**: how many views Protocol B evaluates (10) before the Protocol B runs; the 50-frame study (2b) when the budget left after the main study is known.
* **2, 3 and 7 hung on the pilot run**, which was accepted on 2026-10-14: one `ours_full` model on 300 frames is what makes the study affordable and gives the main window its Protocol B.
* **7 and 10.** Protocol B on 300 frames is defined; what it costs depends on decision 10.
* **2 and 4.** The long model needs about 26 GB of host memory for its images; the machine chosen has to have it.
* **2 and 8.** The subsampled window (8) is a candidate replacement for the contiguous 50-frame study, not for the main one.
* **6 and 7.** With official budgets, the Protocol B targets are "the worst of the methods' bests as their authors run them"; the calibration needs no change.

## What the papers and repositories say

Checked on 2026-09-29 and re-read in full on 2026-10-02, against the papers and the current default branch of each repository.

| Method | Official N3DV result | Settings behind the number |
|---|---|---|
| 4DGaussians (Wu et al.) | 31.15 dB PSNR, 0.016 D-SSIM, 0.049 LPIPS, 40 min, 30 FPS, 90 MB (Table 3); per scene in the appendix (Table 6) | 1352×1014, 300 frames, RTX 3090, 3 000 + 14 000 steps |
| 4DGS native-4D (Yang et al.) | 32.01 dB, 0.014 DSSIM, 0.055 LPIPS, 114 FPS (Table 1); average only | 300 frames, one view held out, 30 000 steps, batch 4, densification stopped at the midpoint |
| Spacetime Gaussians (Li et al.) | full 32.05 dB / 0.044 LPIPS / 200 MB / 140 FPS; lite 31.59 dB / 0.047 LPIPS / 103 MB / 310 FPS (Appendix B, Table 6) | 1352×1014, first camera held out, 300 frames as six 50-frame models, 40–60 min per model on an A6000 |
| Deformable-3DGS (Yang et al.) | not applicable: monocular only | — |

### Corrections produced by the full re-read of 2026-10-02

Recorded in [DISCLOSURES_MULTIVIEW.md](DISCLOSURES_MULTIVIEW.md) §7. None affects a result, since no run has been made.

* **Spacetime Gaussians' test snapshot is per scene**, not 25 000 everywhere (decision 6).
* **4DGS native-4D at 300 frames now uses the official `time_duration: [0, 10]`.** The notebook wrote `[0, (N−1)/30]`, i.e. `[0, 9.967]` at 300 frames. It now writes `[0, N/30]`.
* **The GPU of the 4DGaussians paper is stated**: a single RTX 3090 (§5.1). An earlier version of this page said it was not.
* **The 4DGaussians paper and its repository disagree on two settings.** The paper's appendix (A.1) says "The batch size in training is set to 1" and that the dense point cloud is downsampled "lower than 100k"; the repository's N3DV configs use batch 4 or 2, and its README says the cloud is downsampled "to less than 40000 points". This study follows the repository, which is what produces the runs.
* **The per-frame COLMAP stage of Spacetime Gaussians is not shared between its two variants by default** (decision 3).

And one from the check of 2026-10-09:

* **The papers do not all report LPIPS with VGG on this dataset.** The notebooks and these documents said "LPIPS (VGG), as reported in all the papers". On N3DV two of the three report AlexNet, and the third does not say (decision 9). The notebooks now record both.

Everything else on this page that cites a table, a file or an issue was found as cited, including the line numbers. The quoted sentences were checked on the README files, on the issue threads and on the LaTeX sources of the papers, not on rendered pages.

### Sources

* Wu et al., *4D Gaussian Splatting for Real-Time Dynamic Scene Rendering*, CVPR 2024 — [arXiv 2310.08528](https://arxiv.org/abs/2310.08528), Table 3, §5.1, appendix A.1 and Table 6; repository [`hustvl/4DGaussians`](https://github.com/hustvl/4DGaussians), `arguments/dynerf/`, `arguments/__init__.py`, `scene/gaussian_model.py`, `scripts/downsample_point.py`, README.
* Yang et al., *Real-time Photorealistic Dynamic Scene Representation and Rendering with 4D Gaussian Splatting*, ICLR 2024 — [arXiv 2310.10642](https://arxiv.org/abs/2310.10642), Table 1; repository [`fudan-zvg/4d-gaussian-splatting`](https://github.com/fudan-zvg/4d-gaussian-splatting), `configs/dynerf/`, `scripts/n3v2blender.py`.
* Li et al., *Spacetime Gaussian Feature Splatting*, CVPR 2024 — [arXiv 2312.16812](https://arxiv.org/abs/2312.16812), Appendix B Table 6 (the per-scene table next to it has the same Dynamic 3D Gaussians runs), the implementation details (training time), and the supplementary section *Longer Video Sequence*; repository [`oppo-us-research/SpacetimeGaussians`](https://github.com/oppo-us-research/SpacetimeGaussians), `configs/n3d_lite/`, `configs/n3d_full/`, `thirdparty/gaussian_splatting/arguments/__init__.py`, README, issues [#81](https://github.com/oppo-us-research/SpacetimeGaussians/issues/81) and [#119](https://github.com/oppo-us-research/SpacetimeGaussians/issues/119).
* Luiten et al., *Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis*, 3DV 2024 — [arXiv 2308.09713](https://arxiv.org/abs/2308.09713); repository [`JonathonLuiten/Dynamic3DGaussians`](https://github.com/JonathonLuiten/Dynamic3DGaussians).
* Gao et al., *HiCoM*, NeurIPS 2024 — [arXiv 2411.07541](https://arxiv.org/abs/2411.07541), Table 6 (quotes the Dynamic 3D Gaussians N3DV values from the Spacetime Gaussians paper).
* Li et al., *Neural 3D Video Synthesis from Multi-View Video* — dataset [README](https://github.com/facebookresearch/Neural_3D_Video): "cam00.mp4 is the center reference camera which we held out for testing".

## How to record a decision

When one is taken, do all three of:

1. set the knob in cell 0.1 of the affected notebook, or pass it on the command line as `--set NAME=VALUE` to `scripts/run_benchmark.py` (see the [running notes in the README](../README.md#running-on-a-cloud-gpu-over-ssh));
2. note the choice and the date in this file, in the table at the top and in the entry;
3. update [METHODOLOGY_MULTIVIEW.md](METHODOLOGY_MULTIVIEW.md) if the choice changes what it states as fact.

The window, the Spacetime Gaussians variant and the budget are recorded per run in the benchmark JSON (`num_frames`, `stg_model`, `max_iterations`), so a run always carries the decisions it was made under. **The GPU is not**: nothing in the JSON records which card produced a run, so it has to be written down here and repeated wherever the numbers are quoted.
