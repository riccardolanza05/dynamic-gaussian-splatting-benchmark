# Caveats

What to keep in mind before quoting a number from [RESULTS.md](RESULTS.md), along with the practical reasons behind key protocol choices.

## Both studies

### One run per configuration

Every method, scene and protocol was trained once (a single random seed). Differences of a few tenths of a dB on a single scene—and exact Protocol B crossing times—could shift slightly on a second run.

### A step is not the same amount of work

Methods process different numbers of views per optimisation step (1–24 for 4DGS native-4D on D-NeRF; 2–4 on N3DV). Equal step counts therefore represent unequal amounts of training work; use wall-clock training time or total images seen for fair comparisons.

### Times belong to one GPU and one implementation

Training time and peak VRAM depend on the GPU (a T4 for D-NeRF, an L4 for N3DV) and on the quality of each method's CUDA code, not only on the algorithm. They are not comparable across the two studies, nor with the papers' timings.

### The number of Gaussians is a setting, not a property

It is driven by each method's densification settings. For example, 4DGaussians goes from 31 269 to 120 372 Gaussians on `bouncingballs` just by changing its pruning interval, with the same LPIPS.

### Rendering speed is not measured

Neither study measures frames per second; any FPS quoted comes from the papers.

## Monocular study (D-NeRF)

* **`lego` is not evaluable for 4DGS native-4D**: its run ends without any evaluation (not investigated further). The scene is excluded for that method only.
* **Two 4DGS native-4D Protocol A runs are partial**: `trex` (6 000 steps) and `jumpingjacks` (15 000 of 30 000). With 24 and 16 views per step and up to about a million primitives, 1 000 steps took 1 062 s and 772 s on the T4. Their Protocol B runs are complete.
* **Means use five scenes** (`bouncingballs`, `hellwarrior`, `hook`, `mutant`, `standup`), the ones every method completed, and Protocol A compares the *best* value of each run.
* **Black background**: published D-NeRF numbers on white backgrounds are about 2.5 dB higher for the same model.
* **Small differences between evaluation scripts**: 4DGaussians' own `metrics.py` computes on 8-bit PNGs (37.060 dB where the monitor reads 37.079); Deformable-3DGS's `metrics.py` feeds the pip `lpips` package images in a range it does not expect. The monitor's values are the ones reported.

## Multi-view study (N3DV)

### Protocol A is each method's official budget, not an equal one

17 000 steps for 4DGaussians, 30 000 for the other two, with their official views per step: 34 000–68 000, 120 000 and 60 000 images seen. A method can be ahead because its authors chose a larger budget. Equal-cost comparisons are Protocol B and the time / images-seen axes.

### Spacetime Gaussians is one model for 300 frames, not its paper's six

Its paper covers a sequence with six 50-frame models (32.05 dB). This study trains one `ours_full` model on all 300 frames with upstream's settings, a configuration the paper reports on `flame_salmon` only (29.17 dB at 10 000 steps; 28.43 here). Its training images are kept in host memory as 8-bit integers, so its peak VRAM does not include them (upstream keeps them on the GPU), and its host RAM is 26–30 GB.

### LPIPS has two backbones, and the papers do not agree

Every sample records LPIPS with VGG (`lpips`, as in the monocular study) and AlexNet (`lpips_alex`). Compare `lpips_alex` with the N3DV papers of 4DGS native-4D (0.055) and Spacetime Gaussians (0.044); 4DGaussians' paper (0.049) does not say which backbone it used. All values are computed on images in [0, 1], the convention of the Gaussian Splatting code bases, and should not be compared with LPIPS from other code.

### 4DGS native-4D: a primitive cap and two resumed runs

* **Cap**: on `cook_spinach` the official config ran out of the L4's memory (2.69 M primitives at step 8 000, 21.2 GB used), as reported upstream for 24 GB cards. From that scene on, no method may densify beyond **2 660 000 primitives**, just above the largest count any finished run had reached (2 651 059), so no earlier run would have changed. The runs with the cap also used PyTorch's `expandable_segments` allocator setting, which changes no computation.
* **Resumed runs**: `sear_steak` was stopped by hand at about step 22 240 and resumed from its step-22 000 checkpoint with the repository's own resume mechanism; `cook_spinach` was resumed from step 8 000 with the cap in place. The random draws after the resume differ from an uninterrupted run (like a different seed), and the memory peaks of those two runs cover only the resumed part.
* **Its paper reports the best PSNR during training** (confirmed by the authors in issue #36 of its repository), so the *best* column is the one to compare with its paper; *final* is the one to compare with the other methods.
* **Its run-level model size is its best checkpoint** (`chkpnt_best.pth`, what its renderer loads): on `flame_steak` that is the step-3 000 model (668 MB against 1 657 MB at the end). The cost tables use the size of the last sample.

### `flame_steak` drifts on the held-out camera

On `flame_steak` 4DGS native-4D reaches 32.83 dB at step 3 000 and ends at 29.93 dB, while SSIM stays at 0.95 and the training loss keeps falling: the structure is kept and the colour and brightness of the held-out view drift. 4DGaussians shows the same pattern on that scene (32.31 → 30.75 dB); Spacetime Gaussians does not. The same code behaves normally on the other scenes, so the runs were not repeated. The drift starts before the primitive cap binds.

### Protocol B measures reaching the target, not keeping it

A Protocol B run stops when 2 of its last 3 checks are at or below the target, and reports the first crossing. It does not say the method stays below the target afterwards. On `cook_spinach`, `flame_steak` and `sear_steak` 4DGS native-4D crosses during its early best phase and later rises above the target again in its Protocol A run.

### How the Protocol B runs went

* **4DGS native-4D on `coffee_martini` did not confirm a crossing:** the run hit its compute-credit limit after 193.6 min with three isolated hits below the threshold (never two out of three consecutive checks). It is reported as a lower bound (`> 193.6 min`) and stored as `coffee_martini_f300_loss0p022278_partial`.
* **Only confirmed crossings count:** four runs briefly touched the target once before falling back above it—Spacetime Gaussians on `coffee_martini` (first touch at 16.9 min, confirmed at 21.4 min) and `cook_spinach` (12.0 min vs. 32.0 min), both interrupted by scheduled opacity resets; and 4DGS native-4D on `flame_steak`, `sear_steak` and `flame_salmon_1`.
* **4DGaussians on `flame_steak` is an upper bound:** it had already crossed the target by fine step 768, before Protocol B's minimum check at 1 000 fine steps.
* **One repeated run:** 4DGaussians on `coffee_martini` hit a transient CUDA illegal memory access at fine step 1 630; a second run with identical code completed normally.

### `coffee_martini` includes one unsynchronised camera

`cam13` of `coffee_martini` is out of step with the others (dataset issue [facebookresearch/Neural_3D_Video#5](https://github.com/facebookresearch/Neural_3D_Video/issues/5)). Because all three official repositories keep it as released, this study does the same so results stay comparable with the papers.

### Dynamic 3D Gaussians excluded

Dynamic 3D Gaussians (Luiten et al., 3DV 2024) was studied but excluded from the multi-view benchmark: it is primarily a dense 3D tracking method whose published N3DV quality trails the three benchmarked methods (30.67 dB PSNR, 0.099 LPIPS, 2.7 GB model), its training cost scales linearly with frame count (608 000 steps for 300 frames), it requires foreground masks not provided by N3DV, and early stopping under Protocol B would truncate the sequence rather than reduce quality uniformly.

### Changes to upstream code

Beyond attaching the monitor hook, setting protocol configs, and fixing environment/build issues:

* **Notebook 05 (4DGaussians):** exposes two hard-coded 300-frame constants via an environment variable so shorter windows are possible. At 300 frames the values are unchanged; pristine copies are kept as `*.orig`.
* **Notebook 07 (Spacetime Gaussians):** frees a redundant decoded copy of each training frame that upstream's loader keeps alongside the training tensor (~31 GB at 300 frames, which otherwise overflows 62 GB of host RAM). Training inputs are bit-identical.
* **Notebook 07:** wraps upstream's `test.py` to pass `channel_axis=-1, data_range=1.0` to modern `scikit-image` (affects only a secondary printout from `test.py`).
* **Notebook 06 (4DGS native-4D):** loads checkpoints for video rendering via the repository's own `restore()` helper (the same path `train.py` uses for resuming) instead of a constructor flag that rejects training checkpoints. No upstream file is modified.

### Notebooks 05–07 are generated

The three multi-view notebooks are assembled from a local generator (kept outside the public repo) so that the shared monitor core is byte-identical across all three. The committed `.ipynb` files are the self-contained reference; every notebook was validated end-to-end on real GPU runs.

### Videos instead of a real-time viewer

Notebooks 01–03 include an interactive viewer; notebooks 05–07 instead write four videos at the end of every run (held-out view next to the ground truth, a fixed novel view, a sweep across the rig, a "bullet time" sweep) and, for Protocol A, frames of the held-out view at every snapshot. Nothing measured comes from them.
