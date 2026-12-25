# Reproducing the benchmark

How to train the methods, rebuild the tables and figures, and get the trained models.

## 1. The notebooks

One self-contained notebook per method and setting, in [`notebooks/`](../notebooks):

| Notebook | Method | Setting |
|---|---|---|
| `01_deformable_3dgs_dnerf.ipynb` | Deformable-3DGS | D-NeRF |
| `02_4dgaussians_wu_dnerf.ipynb` | 4DGaussians | D-NeRF |
| `03_4dgs_native4d_fudan_dnerf.ipynb` | 4DGS native-4D | D-NeRF |
| `05_4dgaussians_wu_n3dv.ipynb` | 4DGaussians | N3DV |
| `06_4dgs_native4d_fudan_n3dv.ipynb` | 4DGS native-4D | N3DV |
| `07_spacetime_gaussians_li_n3dv.ipynb` | Spacetime Gaussians | N3DV |

(Number 04 belonged to the method that was set aside.) Each notebook clones its method's official repository, prepares the data, attaches the monitor, trains and writes `<run>/benchmark/benchmark_<protocol>.json`. **Part 1** trains; **Part 2** renders, exports videos and (01–03) opens an interactive viewer, and must not run while a training loop is running. All settings are in cell **0.1**.

## 2. Monocular study on Google Colab

1. Open a notebook in Colab (badge at the top, or *File → Upload notebook*) and pick a **T4 GPU** runtime.
2. In cell 0.1 set the storage (`STORAGE_MODE`), `RUN_MODE` (`"single"` or `"loop"`), the scenes and the protocol (`TRAINING_MODE`).
3. Run Part 1 top to bottom. Results go to Google Drive; an interrupted loop resumes where it stopped when the cell is run again.

The notebooks ship with `TRAINING_MODE = "iterations"` (Protocol A). The Protocol B targets are already in them ([METHODOLOGY.md](METHODOLOGY.md#43-the-targets)); set `TRAINING_MODE = "target_eval_loss"` to run Protocol B. Cell 4.3 prints target candidates from Protocol A runs, and cell 4.4 extracts the first crossing of a Protocol B run.

## 3. Running on a cloud GPU over SSH

The multi-view notebooks detect where they run (a [lightning.ai](https://lightning.ai) Studio, Colab, or any Linux machine with an NVIDIA GPU) and derive every path from one working directory. Every setting of cell 0.1 can be overridden with a `BENCH_<NAME>` environment variable, which `scripts/run_benchmark.py` sets from `--set NAME=VALUE`, so a run can be launched and resumed over SSH without a browser:

```bash
python3 scripts/run_benchmark.py notebooks/05_4dgaussians_wu_n3dv.ipynb \
    --set RUN_MODE=loop --set TRAINING_MODE=iterations
```

This executes Part 1, trains the scenes one after another on the 300-frame window and saves the executed notebook under `logs/`. Finished results are copied with `rclone` (remote `gdrive` by default) to one shared folder, `dgs-benchmark-n3dv`, in the layout the analysis reads. Rerunning the same command skips finished scenes.

Useful settings:

```bash
--set STG_MODEL=ours_full --set STG_BLOCK_FRAMES=300   # notebook 07 as in the study (defaults: ours_lite, six 50-frame blocks)
--set TRAINING_MODE=target_eval_loss                   # Protocol B
--set PREPARE_ONLY=true      # prepare a scene (frames, COLMAP) without training
--set RENDER_VIDEOS=false    # skip the four videos written at the end of a run
--set NUM_FRAMES=50          # the 50-frame window (default 300)
```

Rules that keep the measurements valid:

* **one GPU type for the whole study, one run at a time**: time and peak VRAM are measured, and VRAM is read for the whole device;
* **run notebook 05 first**: it builds the dense COLMAP cloud that 06 reuses; that step needs a CUDA build of COLMAP, so **never prepare notebooks 05/06 on a CPU machine** (it would fall back to, and cache, a sparse cloud). Notebook 07's preparation is safe on a CPU;
* Spacetime Gaussians at 300 frames keeps its training images in host memory: about 24 GB of RAM (the study's machine had 62 GB);
* use `tmux` or similar so a run survives a dropped connection.

**Start with a smoke test** on a new machine: a short run of one scene, written to its own folder, then an estimate of the full study:

```bash
python3 scripts/run_benchmark.py notebooks/05_4dgaussians_wu_n3dv.ipynb \
    --set RUN_MODE=single --set SCENE=sear_steak --set NUM_FRAMES=50 \
    --set MAX_ITERATIONS=2000 --set EVAL_EVERY_N_ITERS=500 \
    --set ROOT_NAME=dgs-smoke --set STORAGE_MODE=local

python3 scripts/estimate_gpu_hours.py <workdir>/bench_out/dgs-smoke
```

The estimate is a lower bound: a short run stops before densification has grown the model, and steps get slower as it grows.

## 4. Rebuilding the analysis

Needs Python 3 with `numpy`, `pandas` and `matplotlib`:

```bash
cd scripts/analysis
./run_all.sh                    # monocular study  -> results/dnerf/analysis/
GS_STUDY=n3dv ./run_all.sh      # multi-view study -> results/n3dv/analysis/
```

Each run rewrites every table, the 46 figures (PNG and PDF), `dashboard_data.json` and the dashboard of its study from the raw JSON. `GS_ROOT=/path` points a study at a copy of the data elsewhere. The rebuilt dashboard loads Chart.js from a CDN; `python3 build_dashboard.py --inline-lib chart.umd.js` embeds it for offline use, as in the committed monocular dashboard. Details, and how to add a method or a scene, in [`scripts/analysis/README.md`](../scripts/analysis/README.md).

## 5. Trained models and videos (multi-view study)

The models and renderings of the multi-view study are too large for the repository (about 550 GB). They are in the GitHub release [**`n3dv-models-v1`**](https://github.com/riccardolanza05/dynamic-gaussian-splatting-benchmark/releases/tag/n3dv-models-v1), one set of files per Protocol A run. Asset names are `<prefix>__<run folder>.<part>`, where the run folder is the one in `results/n3dv/` (e.g. `sear_steak_f300_iters14000`).

| Assets | What they contain |
|---|---|
| `4dgaussian_n3dv_output__<run>.final_model.tar`, `spacetime_gaussians_output__<run>.final_model.tar` | the final model: only the files the official renderer needs ([methodology §3.4](METHODOLOGY.md#34-model-size); about 40–80 MB) |
| `<method>__<run>.results.tar` | the run's `benchmark/` JSON and logs, the four videos (`videos/heldout_vs_gt.mp4`, `novel_fixed_view.mp4`, `rig_sweep.mp4`, `bullet_time.mp4`) and the held-out frames rendered at every snapshot (`evolution/`) |
| `<method>__<run>.snapshots.tar.partNN` | the model saved at every Protocol A sample |
| `run_4dgs_fudan_n3dv_output__<run>.tar.partNN` | 4DGS native-4D: the whole run folder as it was on the training machine: `cfg_args`, `cameras.json`, the `benchmark/` JSON and the training checkpoints (`chkpnt_best.pth`, which its renderer loads, and the last one with the optimizer state) |
| `offload_4dgs_fudan_n3dv_output__<run>_snapshots.tar.partNN` | 4DGS native-4D: its per-sample snapshots (model only, the newest also with optimizer state) |
| `stg_prepared_data__n3dv__<scene>.tar.partNN` | Spacetime Gaussians' prepared input per scene: the extracted frames and the per-frame COLMAP models |
| `partial_…`, `resume_src__…` | the 4DGS native-4D `sear_steak` snapshots before its resume, and the `cook_spinach` checkpoint it was resumed from |

Every group of files comes with a `.SHA256SUMS` file. Files larger than GitHub's 2 GiB limit are split into `.partNN` pieces. To restore one:

```bash
sha256sum -c <name>.SHA256SUMS            # check what was downloaded
cat <name>.tar.part* | tar -x             # join the pieces and extract (a single .tar: tar -xf <name>.tar)
```

The models are trained on the Neural 3D Video dataset (CC BY-NC 4.0) and are shared under the same terms, for non-commercial research. The Protocol B models and the monocular models are not distributed.

## 6. The comparison clips in the README

`scripts/make_n3dv_comparison.sh` builds the held-out camera comparison clip (`media/n3dv/sear_steak_gt_vs_methods.{mp4,gif}`, ground truth and the three methods as a 2×2 grid) from the three `videos/heldout_vs_gt.mp4` of a scene (requires `ffmpeg`). The smooth elliptical 3D orbit clips in `media/n3dv/orbits/` (final models, dynamic 4D) and `media/n3dv/sweeps/` (training evolution on a shared wall-clock timer) are rendered directly from the checkpoints in `n3dv-models-v1` along a shared analytical elliptical trajectory fitted inside the rig's convex hull (details in [`media/README.md`](../media/README.md)). The monocular clips in `media/dnerf/` were exported from Part 2 of notebooks 01–03.
