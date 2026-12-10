# Multi-view results (Neural 3D Video)

This folder is the data root of the **multi-view** study: three dynamic Gaussian Splatting
methods on the six scenes of *Neural 3D Video Synthesis from Multi-View Video*, `cam00`
held out, 1352×1014, on all 300 frames (the main study) and on the first 50 (the secondary
one). The protocol is documented in
[`docs/METHODOLOGY_MULTIVIEW.md`](../../docs/METHODOLOGY_MULTIVIEW.md).

**What is here.** The 36 runs of the main study (three methods × six scenes, 300 frames, one NVIDIA L4): 18 Protocol A runs (`<scene>_f300_iters<N>`) and 18 Protocol B runs (`<scene>_f300_loss<target>`), one folder per run with its `benchmark/` JSON: the configuration, the evaluation samples, the per-sample memory series and the attempt log. A Protocol B JSON also records its `first_crossing` (METHODOLOGY_MULTIVIEW §7). One Protocol B run was stopped before a confirmed crossing and is kept as `..._partial` (DISCLOSURES_MULTIVIEW §14). Two 4DGS native-4D Protocol A runs were resumed after an interruption; they also keep the JSON written before the resume (`benchmark_iterations.before_resume.json`), which the analysis ignores (DISCLOSURES_MULTIVIEW §10). The trained models, snapshots and videos are not in the repository. The results are discussed in [`docs/RESULTS_MULTIVIEW.md`](../../docs/RESULTS_MULTIVIEW.md). No 50-frame run has been made.

```
results/n3dv/
├── 4dgaussian_n3dv_output/       notebook 05
├── 4dgs_fudan_n3dv_output/       notebook 06
├── spacetime_gaussians_output/   notebook 07 (one ours_full model per scene: <scene>_f300_iters30000_full_block300)
└── analysis/                     written by the pipeline: main study, 300 frames
```

with the same `<run>/benchmark/benchmark_<protocol>.json` layout as the monocular study. The notebooks write to the machine that has the GPU; the study's runs were copied from there into this layout.

**Run folders say what they are.** The name carries the frame window and the budget —
`<scene>_f300_iters14000` for a Protocol A run of 4DGaussians on the main window,
`<scene>_f50_loss<target>` for Protocol B — so runs made with different windows cannot be
mixed. The two Spacetime Gaussians variants share one method folder: `ours_full` runs end in
`_full` (`<scene>_f300_iters30000_full`), `ours_lite` runs have no tag, and every JSON
records its variant (`stg_model`). A Spacetime Gaussians run at 300 frames also has a
`blocks/` folder with the JSON of each of its six 50-frame models; the analysis reads only
the merged `benchmark/` JSON.

To build the tables, figures and dashboard once the runs are here:

```bash
cd results/analysis/scripts
GS_ROOT="$(pwd)/../../n3dv" GS_STUDY=n3dv ./run_all.sh        # main study, 300 frames
GS_ROOT="$(pwd)/../../n3dv" GS_STUDY=n3dv_f50 ./run_all.sh    # secondary study, 50 frames
```

Everything lands in `results/n3dv/analysis/` and `results/n3dv/analysis_f50/`, leaving the
monocular study untouched. Runs of both windows sit side by side in the same method folders;
each study keeps only the runs of its own window. The two Spacetime Gaussians variants are
reported as two methods, and a variant with no run is left out. Besides the tables of the
monocular study, the pipeline writes `tables/table_official_readout.csv`: each Protocol A
run read at the step its authors read it (the per-scene test snapshot for Spacetime
Gaussians), next to its end and its best. The folder-to-label mapping is in
`results/analysis/scripts/study.py`.
