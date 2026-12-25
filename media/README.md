# Media

Visual clips embedded in the main [README](../README.md). They are for qualitative inspection only; all quantitative metrics are computed directly from the training runs in `results/`.

## Monocular study (`dnerf/bouncingballs/<method>/`)
Reconstructions of *bouncingballs* exported from Part 2 of notebooks 01–03 (fixed camera, moving camera, and a screen recording of the interactive viewer). Each GIF is a compact preview of the adjacent MP4.
* Some clips use a white background (chosen at render time), whereas all benchmark metrics use black.
* The 4DGS native-4D fixed- and moving-camera clips were exported at 400×400 (half the resolution of the other methods).

## Multi-view study (`n3dv/`)
* **`sear_steak_gt_vs_methods.{gif,mp4}`** — *sear_steak* from the held-out camera `cam00` (never seen during training): ground truth alongside the final Protocol A model of each method. The GIF crops the moving region (3.5 s); the MP4 shows the full frame for all 10 s. Built with `scripts/make_n3dv_comparison.sh`.
* **`orbits/<scene>_orbit.mp4` and `flame_salmon_1_orbit.gif`** — **4D final-model elliptical orbits** for all six N3DV scenes. All three final Protocol A models play all 300 real video frames (`10 s`, 30 fps) in sync while a virtual camera completes one smooth analytical elliptical 3D revolution around the scene's focus point.
* **`sweeps/<scene>_sweeps.mp4` and `sear_steak_evolution.gif`** — **training-evolution elliptical orbits** for all six N3DV scenes. With scene time frozen at the midpoint (`frame 150`), the camera completes two smooth 12-second elliptical revolutions (`24 s`, 30 fps) while each panel advances through its Protocol A training snapshots on a shared wall-clock training timer:
  * **Phase 1 (first 16 s, 1× clock):** runs from `0 min` until both 4DGaussians and Spacetime Gaussians finish (~81–111 min).
  * **Phase 2 (last 8 s, 7–9× fast-forward):** 4DGaussians and Spacetime Gaussians hold their final models (`DONE`) while 4DGS native-4D finishes its full 30 000-step run (~404–483 min).
* **Orbit geometry:** both `orbits/` and `sweeps/` use an analytical 3D elliptical trajectory fitted directly to the capture rig's curved surface, strictly contained inside the 2D convex hull of the real cameras (90% margin), aimed at the least-squares intersection of the rig's optical axes with a horizon-locked `up` vector (`roll = 0°`, no post-hoc 2D stabilisation warp). Because the trajectory is similarity-invariant, all three methods render the exact same physical 3D path despite different internal world coordinates.

## Licences
The D-NeRF clips render models trained on the D-NeRF dataset (Pumarola et al., CVPR 2021). The N3DV clips contain frames and renderings from the Neural 3D Video dataset (Li et al., CVPR 2022, [facebookresearch/Neural_3D_Video](https://github.com/facebookresearch/Neural_3D_Video)), licensed CC BY-NC 4.0, and are shared under the same terms for non-commercial research with attribution.
