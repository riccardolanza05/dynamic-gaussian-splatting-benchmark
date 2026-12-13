# Results: raw data and analysis

The raw measurements of every run, and the tables, figures and dashboards built from them. What the numbers say is in [docs/RESULTS.md](../docs/RESULTS.md).

```
results/
├── dnerf/                          monocular study (D-NeRF, Tesla T4)
│   ├── deformablegaussian/         notebook 01
│   ├── 4dgaussian_output/          notebook 02
│   ├── 4dgs_fudan_output/          notebook 03
│   └── analysis/                   tables, figures, dashboard
└── n3dv/                           multi-view study (Neural 3D Video, NVIDIA L4)
    ├── 4dgaussian_n3dv_output/     notebook 05
    ├── 4dgs_fudan_n3dv_output/     notebook 06
    ├── spacetime_gaussians_output/ notebook 07
    └── analysis/                   tables, figures, dashboard
```

The method folders keep the names the notebooks write, so a new run can be copied in as it is.

## Run folders

One folder per run, named after the scene and the protocol:

| Name | Meaning |
|---|---|
| `<scene>_iters<N>` (D-NeRF), `<scene>_f300_iters<N>` (N3DV, 300 frames) | Protocol A: trained to a budget of N steps of the main stage |
| `<scene>_loss0p005083`, `<scene>_f300_loss0p016021` | Protocol B: trained to the L1 target in the name (`0p016021` = 0.016021) |
| `…_full_block300` | Spacetime Gaussians, `ours_full`, one model for the 300 frames |
| `…_partial` | stopped before the end: 4DGS native-4D `trex` and `jumpingjacks` (D-NeRF, Protocol A); `coffee_martini` (N3DV, Protocol B, no confirmed crossing) |

Inside each run folder, `benchmark/` contains:

* **`benchmark_config.json`** — run configuration (method, scene, iteration budget, views per step, resolution, frame count).
* **`benchmark_iterations.json`** (Protocol A) or **`benchmark_target_eval_loss.json`** (Protocol B) — top-level summary (status, best PSNR, peak VRAM, final model size, and Protocol B's `first_crossing` record) plus an `entries` list with one record per evaluation checkpoint:
  * quality metrics: `psnr`, `ssim`, `lpips` (VGG), `lpips_alex` (N3DV), `eval_l1_loss`;
  * progress & size: `iteration`, `images_seen`, `training_time_s`, `num_gaussians`;
  * N3DV-only: running memory peaks (`peak_vram_mb_so_far`, `peak_host_ram_mb_pss_so_far`) and per-checkpoint model size (Protocol A).
* **N3DV-only auxiliary logs:** `resource_series.json` (GPU/RAM samples recorded every 2 s) and `attempts.txt`. The two resumed 4DGS native-4D runs also keep `benchmark_iterations.before_resume.json`, which the analysis scripts ignore.

Field definitions are in [docs/METHODOLOGY.md](../docs/METHODOLOGY.md#3-how-the-measurements-are-taken). Trained models, videos and snapshots are not in the repository: see [docs/REPRODUCING.md](../docs/REPRODUCING.md#5-trained-models-and-videos-multi-view-study).

## Analysis outputs

Written by `scripts/analysis/run_all.sh` (`GS_STUDY=n3dv` for the multi-view study):

* `analysis/tables/`: `runs_summary.csv` (one row per run; Protocol B values at the first crossing in the `fc_*` columns), `curves_all.csv` (every sample of every run), and the per-protocol tables;
* `analysis/figures/`: the figures cited in the docs (the full set of 46 is regenerated locally);
* `analysis/benchmark_dashboard.html`: an interactive page with every curve and table; download it and open it in a browser.

## Licences

D-NeRF (Pumarola et al., CVPR 2021) and Neural 3D Video (Li et al., CVPR 2022, CC BY-NC 4.0) are not redistributed here. The JSON files contain only measurements.
