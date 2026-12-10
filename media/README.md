# Media

Clips shown in the main [README](../README.md). They are for looking at the results; nothing measured comes from them.

* `dnerf/bouncingballs/<method>/`: the D-NeRF scene *bouncingballs* reconstructed by each method, exported from Part 2 of notebooks 01–03 (a fixed camera, a moving camera, and a screen recording of the interactive viewer). Each GIF is a short preview of the MP4 next to it. Some clips use a white background (chosen at render time), while the metrics use black; the 4DGS native-4D fixed- and moving-camera clips are at 400×400, half the resolution of the others.
* `n3dv/sear_steak_gt_vs_methods.{gif,mp4}`: the N3DV scene *sear_steak* seen by the held-out camera `cam00`, which no method was trained on: the ground truth next to the final Protocol A model of each method. The GIF is a 3.5 s crop around the moving part; the MP4 is the whole frame for the full 10 s. Built by `scripts/make_n3dv_comparison.sh` from the runs' `heldout_vs_gt.mp4` videos.

**Licences.** The D-NeRF clips are renderings of models trained on the D-NeRF dataset (Pumarola et al., CVPR 2021). The N3DV clips contain frames of, and renderings of models trained on, the Neural 3D Video dataset (Li et al., CVPR 2022, [facebookresearch/Neural_3D_Video](https://github.com/facebookresearch/Neural_3D_Video)), licensed CC BY-NC 4.0: they are shared under the same terms, for non-commercial use, with attribution to its authors.
