# Decisions

The judgement calls behind the benchmark: what was chosen, when and why. All are settled. Decisions of the multi-view study keep the numbers they had while the study was planned, because the notebooks refer to them by number (1 and 5 concerned a method that was later set aside). The full discussion of each, with every alternative weighed, is in the git history of `docs/OPEN_DECISIONS_MULTIVIEW.md`.

## Monocular study (D-NeRF)

The choices of the first study are explained where they are applied, in [METHODOLOGY.md](METHODOLOGY.md#51-d-nerf): black background, 800×800, the same 30 000 steps for every method split into the same warm-up and main phases, each method's official per-scene configuration, the *best* value of each run as the comparison point, and the L1 target rule of Protocol B.

## Multi-view study (N3DV)

### 2. Temporal window, and one Spacetime Gaussians model

*Decided 2026-10-02 and 2026-10-13.* **All 300 frames**, what the three papers report, so that every result can be checked against a published number (in the monocular study that check is what exposed the background issue). On that window **Spacetime Gaussians is trained as one `ours_full` model** instead of its paper's six 50-frame models:

* the six-model layout would have cost about 100 L4-hours for Protocol A alone (73 of them for Spacetime Gaussians, in two variants); one model brought the estimate to about 39;
* it makes Protocol B defined for every method (six independent models have no single "first time the target is reached");
* the paper supports it ("Our method also supports using a single model to represent more frames") and reports it on `flame_salmon`: 29.17 dB at 10 000 steps against 29.48 for six models. Upstream's settings are kept unchanged.

It was accepted after a pilot run on `flame_salmon_1` (2026-10-13): 28.82 dB at 10 000 steps, 28.65 at 30 000, slight blur only on the fast torch and hand. A **50-frame secondary study** is supported by the notebooks (`NUM_FRAMES=50`) but was not run.

### 3. Which Spacetime Gaussians variant

*Decided 2026-10-13.* **`ours_full` only**: the method as its authors present it (a small network turns per-Gaussian features into colour). The `ours_lite` variant (direct colour, closer in kind to the other two methods) was dropped with the six-model layout to fit the budget.

### 4. Which GPU

*Decided 2026-10-14.* **One NVIDIA L4 (24 GB) machine for every run** (lightning.ai `g6.4xlarge`, 16 vCPUs, 62 GB of host memory), on the Studio whose software the notebooks were tested on (Python 3.12.11, PyTorch 2.8.0 + CUDA 12.8). A T4 machine would hold the models on the GPU but not Spacetime Gaussians' 24 GB of images in its 16–31 GB of host memory, and the T4 has about a quarter of the L4's arithmetic throughput; a cheaper L4 machine on another cluster came with different software, which would have added a second difference to the timings. Interruptible machines were allowed (same machine and software); an interrupted run restarts from step 0 and records its attempt number, unless it is resumed from its own checkpoint (two 4DGS native-4D runs, see [CAVEATS.md](CAVEATS.md#4dgs-native-4d-a-primitive-cap-and-two-resumed-runs)).

### 6. Protocol A budget

*Decided 2026-10-02.* **Each method at its official N3DV budget** (3 000 + 14 000 steps, 30 000, 30 000), not a common 30 000. The monocular study had shown that a step is not a common unit of work, and a common 30 000 would run 4DGaussians at nearly twice its official budget. What is lost is an "at equal steps" table; comparisons are on time and images seen. Each run is sampled about 30 times. Spacetime Gaussians is also read at the per-scene snapshot its own configs evaluate (25 000 steps; 10 000 on `coffee_martini`, 12 000 on `flame_salmon_1`).

### 7. Protocol B on the 300-frame window

*Settled 2026-10-13 by decision 2.* With one Spacetime Gaussians model, Protocol B runs on the main window for all three methods.

### 8. A temporally subsampled window

*Decided 2026-10-13: not run.* A window of one frame in six (50 frames spanning the whole 10 s) was proposed to make a short study representative of the whole scene. The main study already covers the whole sequence, and the subsampled one would not be comparable with any paper.

### 9. LPIPS code

*Decided 2026-10-09.* Rule: if all methods compute the metric with the same code, use that code; otherwise use one module for all. The three repositories bundle the **same `lpipsPyTorch` module** (identical file hashes) and call it on images in [0, 1], so that module is used for all three, as in the monocular study. Because the papers disagree on the backbone, **both VGG and AlexNet are recorded**.

### 10. How many views a Protocol B check evaluates

*Decided 2026-12-08.* **All 300 test views at every check**, made affordable by adaptive sampling (decision 12). A 50-view subset would have been cheaper, but it would decide the stop on different views from those the targets were calibrated on.

### 11. The unsynchronised camera of `coffee_martini`

*Decided 2026-10-15.* **`cam13` is used as released**, as all three repositories do (the Spacetime Gaussians authors confirm it in their issue #105), so the data matches the published numbers and is the same for every method. The dataset maintainer suggests excluding it (dataset issue #5); its effect is limited to one scene and equal for all methods.

### 12. Protocol B sampling and stopping

*Decided 2026-12-05 and 2026-12-08.* **One real Protocol B run per method and scene** (18 runs). Reading the crossing off the Protocol A curves was considered (it worked to a median 7% on D-NeRF) but kept only as a comparison; on N3DV it turned out to be off by a median 33%, so the real runs were needed.

* **Target**: 5% above the worst of the three methods' minimum L1, as in the monocular study.
* **Checks**: all 300 views; sparse while far from the crossing predicted by the method's Protocol A curve, every 2 minutes of training from 0.6 × that prediction or once the L1 is within 10% of the target.
* **Stop**: 2 of the last 3 checks at or below the target. It was first "2 consecutive"; a pilot run of 4DGaussians on `sear_steak` showed its L1 moving by about 7% between checks (0.01580 hit, 0.01621, 0.01585 hit, 0.01792 against 0.016021), so two in a row never came in 25 minutes.
* **First crossing**: found to 30 s of training by evaluating, in order, model copies kept in host memory every 30 s; the crossing of the confirmed episode is reported, earlier isolated touches are listed separately. Hits before 1 000 main-stage steps are ignored, as in the monocular study.
* **Safety cap**: 2.5 × the predicted time + 30 minutes.

### 13. A primitive cap for 4DGS native-4D

*Decided 2026-12-06.* Its official config ran out of GPU memory on `cook_spinach`. Of the options (the authors' own remedy of a primitive cap, a 48 GB GPU that would make its times incomparable, or reporting the failure), the cap was chosen: **no method densifies beyond 2 660 000 primitives**, a value no finished run had exceeded. See [CAVEATS.md](CAVEATS.md#4dgs-native-4d-a-primitive-cap-and-two-resumed-runs).

### Dynamic 3D Gaussians: set aside

*Decided 2026-10-02, before any run.* Dynamic 3D Gaussians (Luiten et al., 3DV 2024) accepts multi-camera input and had its own notebook. It was set aside on the strength of published numbers and of what including it required; **nothing about it was measured here**.

* Its only published N3DV result (Spacetime Gaussians paper, Appendix B, Table 6, made by those authors with their own tuning) is last in quality: 30.67 dB and 0.099 LPIPS against 31.59–32.05 dB and 0.044–0.047, with a 2.7 GB model against 103–200 MB. It wins only on rendering speed (460 FPS against 140–310), which this benchmark does not measure and which matters little above about 120 FPS for smooth playback.
* It costs a fixed number of steps per frame (108 000 at 50 frames, 608 000 at 300), which had forced a 50-frame main window; it needs foreground masks N3DV does not provide; its authors released no N3DV configuration; and stopping it early truncates the sequence, so Protocol B would not have been comparable.
* It is a tracking method (*Tracking by Persistent Dynamic View Synthesis*): it trades image quality for dense 3D tracking, which this benchmark does not measure.

## Corrections made before the runs

Found by re-reading every cited source (2026-10-02) and by the first smoke and pilot runs on a GPU (2026-10-09 and 2026-10-13). They are listed because earlier versions of the documents, in the git history, say otherwise. None affects a reported result.

* **Reflected cameras in the shared COLMAP stage.** The conversion of the dataset's poses flipped one axis too many, so every camera rotation was a reflection. COLMAP then triangulated 357 points (3 926 after the fix) and 4DGaussians reached 25.30 dB on `sear_steak` against 32.49 in its paper. After the fix dense fusion gave 404 259 points and the pilot run 31.38 dB. The stage now asserts proper rotations.
* **4DGaussians' views per step.** The notebook had forced 4 on every scene; the official configs use 2 on four scenes. It now reads the official value.
* **Spacetime Gaussians' evaluated snapshot is per scene** (25 000, 10 000 or 12 000 steps), not 25 000 everywhere.
* **4DGS native-4D's time span** at 300 frames is now the official `[0, 10]` (it was `[0, 9.967]`).
* **LPIPS**: "VGG, as in all the papers" was wrong on N3DV, and the pip `lpips` package on rescaled inputs is not what the repositories compute (decision 9).
* **Notebook 06 could not render its model** (a training checkpoint passed where an initial point cloud was expected); found on a CPU before any GPU run and fixed without changing repository files.
* **The 4DGaussians paper and repository disagree** on views per step (1 against 2–4) and on the point-cloud cap (100 000 against 40 000); the runs follow the repository.
