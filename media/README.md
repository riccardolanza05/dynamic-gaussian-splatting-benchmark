# Media

Visual clips embedded in the main [README](../README.md). They are for qualitative inspection only; all quantitative metrics are computed directly from the training runs in `results/`.

## Monocular study (`dnerf/bouncingballs/<method>/`)
Reconstructions of *bouncingballs* exported from Part 2 of notebooks 01–03 (fixed camera, moving camera, and a screen recording of the interactive viewer). Each GIF is a compact preview of the adjacent MP4.
* Some clips use a white background (chosen at render time), whereas all benchmark metrics use black.
* The 4DGS native-4D fixed- and moving-camera clips were exported at 400×400 (half the resolution of the other methods).

## Multi-view study (`n3dv/`)
* **`sear_steak_gt_vs_methods.{gif,mp4}`** — *sear_steak* from the held-out camera `cam00` (never seen during training): ground truth alongside the final Protocol A model of each method. The GIF crops the moving region (3.5 s); the MP4 shows the full frame for all 10 s. Built with `scripts/make_n3dv_comparison.sh`.
* **`sweeps/<scene>_sweeps.mp4` and `sear_steak_orbit.gif`** — **orbiting training-evolution comparisons** for all six N3DV scenes. With scene time frozen at the midpoint (`frame 150`), the camera sweeps continuously across the capture rig along the exact same physical path for all three methods while each panel advances through its Protocol A training snapshots on a shared wall-clock training timer:
  * **Phase 1 (first 15 s, 1× clock):** runs from `0 min` until both 4DGaussians and Spacetime Gaussians finish (~81–111 min).
  * **Phase 2 (last 7.5 s, 7–9× fast-forward):** 4DGaussians and Spacetime Gaussians hold their final models (`DONE`) while 4DGS native-4D finishes its full 30 000-step run (~404–483 min).
  * **Stabilisation:** because the real rig cameras do not lie on a smooth curve, camera motion is stabilised with `ffmpeg` (`vid.stab`, 8% zoom) using a single transform computed once on Spacetime Gaussians' clean final-model sweep and applied identically to all three panels.

## Licences
The D-NeRF clips render models trained on the D-NeRF dataset (Pumarola et al., CVPR 2021). The N3DV clips contain frames and renderings from the Neural 3D Video dataset (Li et al., CVPR 2022, [facebookresearch/Neural_3D_Video](https://github.com/facebookresearch/Neural_3D_Video)), licensed CC BY-NC 4.0, and are shared under the same terms for non-commercial research with attribution.
