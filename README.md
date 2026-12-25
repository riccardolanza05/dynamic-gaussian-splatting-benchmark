# Dynamic Gaussian Splatting Benchmark

**Which method should you use to turn videos of a moving scene into a 3D scene you can watch from any viewpoint?** This project compares four recent methods built on *Gaussian Splatting*, which represents a scene as millions of small coloured blobs ("Gaussians"); the dynamic variants also learn how the blobs move over time. Each method is trained with its authors' official code, measured with the same tool, and scored on two things: **how good the result looks** and **what it costs** (training time, GPU memory, file size).

The study covers two settings:

| | Monocular (one camera) | Multi-view (many cameras) |
|---|---|---|
| Dataset | [D-NeRF](https://github.com/albertpumarola/D-NeRF): 8 synthetic scenes, one camera moving around the object | [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video) (N3DV): 6 real kitchen scenes, 18–21 fixed cameras, 300 frames each |
| Methods | Deformable-3DGS, 4DGaussians, 4DGS native-4D | 4DGaussians, 4DGS native-4D, Spacetime Gaussians |
| GPU | NVIDIA T4 (Google Colab) | NVIDIA L4 (lightning.ai) |
| Training runs | 46 | 36 |

## How the comparison works

* **Same measuring tool for every method.** A small monitor is attached to each method's own training loop, without changing how it trains. While the model trains, the monitor periodically renders views the model never saw and compares them with the real images (the *ground truth*), recording quality and cost.
* **Quality** is measured with the standard image metrics: PSNR (higher is better, in dB), SSIM (higher is better) and LPIPS (lower is better, closer to human judgement).
* **Two questions, two protocols:**
  * **Protocol A, a fixed training budget**: how good does each method get, and at what cost? (Monocular: the same 30 000 steps for all. Multi-view: each method's official recipe.)
  * **Protocol B, a fixed quality target**: how long does each method take to reach the *same* quality? Training stops as soon as the method reaches a per-scene target, common to all methods.

The details are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Monocular study (D-NeRF)

*bouncingballs*, reconstructed by each method from a single moving camera. Click a clip for the full-resolution video.

| | **Deformable-3DGS** | **4DGaussians** | **4DGS native-4D** |
|---|:---:|:---:|:---:|
| **Fixed camera** | [![Deformable-3DGS, fixed camera](media/dnerf/bouncingballs/deformable-3dgs/fixed_camera.gif)](media/dnerf/bouncingballs/deformable-3dgs/fixed_camera.mp4) | <sub>not exported</sub> | [![4DGS native-4D, fixed camera](media/dnerf/bouncingballs/4dgs-native4d/fixed_camera.gif)](media/dnerf/bouncingballs/4dgs-native4d/fixed_camera.mp4) |
| **Moving camera** | [![Deformable-3DGS, moving camera](media/dnerf/bouncingballs/deformable-3dgs/moving_camera.gif)](media/dnerf/bouncingballs/deformable-3dgs/moving_camera.mp4) | [![4DGaussians, moving camera](media/dnerf/bouncingballs/4dgaussians/moving_camera.gif)](media/dnerf/bouncingballs/4dgaussians/moving_camera.mp4) | [![4DGS native-4D, moving camera](media/dnerf/bouncingballs/4dgs-native4d/moving_camera.gif)](media/dnerf/bouncingballs/4dgs-native4d/moving_camera.mp4) |
| **Interactive viewer** | [![Deformable-3DGS, viewer](media/dnerf/bouncingballs/deformable-3dgs/realtime_viewer.gif)](media/dnerf/bouncingballs/deformable-3dgs/realtime_viewer.mp4) | [![4DGaussians, viewer](media/dnerf/bouncingballs/4dgaussians/realtime_viewer.gif)](media/dnerf/bouncingballs/4dgaussians/realtime_viewer.mp4) | [![4DGS native-4D, viewer](media/dnerf/bouncingballs/4dgs-native4d/realtime_viewer.gif)](media/dnerf/bouncingballs/4dgs-native4d/realtime_viewer.mp4) |

Means over the five scenes all methods completed:

| Method | PSNR (A, best) | training time (A) | peak GPU memory (A) | time to the target (B) | model size at the target (B) |
|---|---|---|---|---|---|
| Deformable-3DGS | **40.76 dB** | 36.7 min | 3.3 GB | 6.7 min | **12.2 MB** |
| 4DGaussians | 37.81 dB | **18.8 min** | **1.6 GB** | **3.5 min** | 17.9 MB |
| 4DGS native-4D | 34.92 dB | 113 min | 2.3 GB | 16.0 min | 70.0 MB |

* **Deformable-3DGS gives the best images** on every scene, about 3 dB ahead, at twice the training time of 4DGaussians.
* **4DGaussians gives the best quality for the cost**: half the training time, the least memory, the fastest to the common target.
* **4DGS native-4D is the most expensive** and loses quality if trained past an early peak: with one camera, each of its time-limited blobs is seen by very few images.

![PSNR against training time, per scene](results/dnerf/analysis/figures/08_psnr_vs_traintime.png)

## Multi-view study (Neural 3D Video)

*sear_steak*, seen by camera `cam00`, which is held out from training: the real video (ground truth) next to each method. Click for the full frame and the whole 10 seconds.

[![sear_steak: ground truth and the three methods on the held-out camera](media/n3dv/sear_steak_gt_vs_methods.gif)](media/n3dv/sear_steak_gt_vs_methods.mp4)

The three final Protocol A models side by side on *flame_salmon_1*: all 300 real video frames (`10 s`) play in real time while a horizon-locked camera glides along a smooth elliptical 3D orbit inside the capture rig (exact same physical trajectory for all three methods, `roll = 0°`). Click for the full-resolution MP4; all six scenes are in [`media/n3dv/orbits/`](media/n3dv/orbits).

[![flame_salmon_1: 4D elliptical orbit of the final models, three methods side by side](media/n3dv/flame_salmon_1_orbit.gif)](media/n3dv/orbits/flame_salmon_1_orbit.mp4)

How the three models converge during training (*sear_steak*, scene time frozen at the midpoint `frame 150`), viewed along the same smooth elliptical 3D orbit while all three panels **evolve side by side on a shared training-time clock** (the bottom bar shows elapsed training minutes, live step, PSNR and model size; once 4DGaussians and Spacetime Gaussians finish, the clock fast-forwards so 4DGS native-4D's full 404-minute run fits in 24 s). Click for the full-resolution MP4; all six scenes are in [`media/n3dv/sweeps/`](media/n3dv/sweeps).

[![sear_steak: smooth elliptical orbit during training, three methods side by side](media/n3dv/sear_steak_evolution.gif)](media/n3dv/sweeps/sear_steak_sweeps.mp4)


Means over the six scenes (all 300 frames, 300 test images per scene):

| Method | PSNR (A, end) | training time (A) | model size (A) | time to the target (B, median) | first to the target (B) |
|---|---|---|---|---|---|
| 4DGaussians | 30.96 dB | **69 min** | **38 MB** | **12.5 min** | 2 of 6 scenes |
| 4DGS native-4D | 30.90 dB | 456 min | 1 648 MB | 25.2 min ¹ | 0 of 6 |
| Spacetime Gaussians | **31.22 dB** | 86 min | 56 MB | 15.5 min | **4 of 6** |

¹ One run stopped before reaching the target; counted at its lower bound.

* **Image quality does not separate the methods**: their PSNR is within 0.32 dB, and the winner changes from scene to scene.
* **Cost does, by an order of magnitude**: 4DGS native-4D trains 5–7 times longer and its models are 22–46 times larger.
* **To reach the same quality, Spacetime Gaussians is first on 4 scenes of 6 and 4DGaussians on the other 2**, with the lowest median time and always the smallest model; 4DGS native-4D is never first.

![Final comparison, scene by scene](results/n3dv/analysis/figures/45_final_scene_comparison.png)

## What the two studies say together

* **4DGaussians is the cheapest method in both settings**, and a safe default when time or disk matter.
* **4DGS native-4D is the most expensive in both**, and often reaches its best early and then gets worse on the views it was not trained on.
* **The most accurate method depends on the setting**: with one camera Deformable-3DGS is clearly ahead; with many cameras the methods tie and cost decides.
* **"Equal budget" needs a definition**: equal steps, equal images and equal time can give different winners, so all three are reported.

Every number, with its caveats: [docs/RESULTS.md](docs/RESULTS.md). One run per method and scene (one seed): small differences on a single scene are not significant.

## Repository map

```
├── notebooks/   one notebook per method and setting: 01–03 monocular, 05–07 multi-view
├── docs/
│   ├── METHODOLOGY.md    how everything is measured, protocols, targets, alignments
│   ├── RESULTS.md        all results, both studies, and what they mean
│   ├── CAVEATS.md        limitations, protocol choices, and what to keep in mind
│   ├── REPRODUCING.md    how to rerun training and analysis; trained models
│   └── REFERENCES.md     papers and BibTeX
├── results/     raw measurements of every run, and tables, figures, dashboards (dnerf/, n3dv/)
├── scripts/     launching runs over SSH, GPU-hour estimate, the analysis pipeline (analysis/)
└── media/       the clips shown above
```

**Reproduce**: open a notebook in Colab or run it on a cloud GPU with `scripts/run_benchmark.py`; rebuild every table and figure with `scripts/analysis/run_all.sh`. See [docs/REPRODUCING.md](docs/REPRODUCING.md). The trained multi-view models, with their videos, are in the GitHub release [`n3dv-models-v1`](https://github.com/riccardolanza05/dynamic-gaussian-splatting-benchmark/releases/tag/n3dv-models-v1) ([what it contains](docs/REPRODUCING.md#5-trained-models-and-videos-multi-view-study)).

## Acknowledgements

This work was carried out as an independent research project at Politecnico di Milano. Thanks to Prof. Simona Perotto (Politecnico di Milano) for academic supervision and to Leonardo Locatelli (Adapta Studio) for the collaboration.

The benchmark builds on the official implementations of [Deformable-3DGS](https://github.com/ingra14m/Deformable-3D-Gaussians), [4DGaussians](https://github.com/hustvl/4DGaussians), [4DGS native-4D](https://github.com/fudan-zvg/4d-gaussian-splatting) and [Spacetime Gaussians](https://github.com/oppo-us-research/SpacetimeGaussians), and on the D-NeRF dataset (Pumarola et al., CVPR 2021) and the Neural 3D Video dataset (Li et al., CVPR 2022, CC BY-NC 4.0). Their code is not redistributed here: the notebooks clone it at run time, under its own licence. The `render.py` written by the 4DGS native-4D notebook derives from the Inria 3D Gaussian Splatting code and keeps its copyright header. The N3DV clips and models are shared under the dataset's CC BY-NC 4.0 licence ([media/README.md](media/README.md)).

> **AI disclosure.** This repository and part of the code used to extract the metrics (the benchmark monitor injected into each training loop, the per-scene preparation code, the analysis pipeline in `scripts/analysis/`) were generated with AI assistance (Anthropic's Claude), starting from the code of the official repository of each method. The training code of each method is the official one, cloned at run time and modified only as described in [docs/METHODOLOGY.md](docs/METHODOLOGY.md), and every number reported here comes from real training runs whose raw logs are included in `results/`. The documentation was checked against the raw data and the original papers.
