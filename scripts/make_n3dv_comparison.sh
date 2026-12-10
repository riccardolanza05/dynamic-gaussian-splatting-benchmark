#!/usr/bin/env bash
# Build the README comparison of the multi-view study: the held-out camera (cam00) of one
# N3DV scene, ground truth next to the three methods, as a 2x2 grid.
#
#   scripts/make_n3dv_comparison.sh <4dgaussians.mp4> <4dgs_native4d.mp4> <spacetime.mp4> <out_dir> [scene]
#
# Inputs are the heldout_vs_gt.mp4 videos written at the end of a Protocol A run
# (<run>/videos/, also inside the run archives of the GitHub release): each frame is
# the render (left half) next to the ground truth (right half), 1352x1014 each.
# Outputs: <scene>_gt_vs_methods.mp4 (whole frame, 10 s) and <scene>_gt_vs_methods.gif
# (a crop around the moving part of the scene, 3.5 s). Needs ffmpeg with drawtext.
set -euo pipefail
WU=$1; FUDAN=$2; STG=$3; OUT=$4; SCENE=${5:-sear_steak}
FONT=${FONT:-$(fc-match -f '%{file}' 'sans:bold')}
CROP=${CROP:-880:660:40:354}          # w:h:x:y of the GIF crop, in 1352x1014 pixels
mkdir -p "$OUT"

label() {  # $1 text -> drawtext filter
  echo "drawtext=fontfile=$FONT:text='$1':x=10:y=10:fontsize=h/14:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6"
}

grid() {  # $1 pre-filter applied to each 1352x1014 panel, $2 panel w, $3 panel h
  local pre=$1 w=$2 h=$3
  echo "[0:v]crop=1352:1014:1352:0,$pre,scale=$w:$h,$(label 'Ground truth')[g];\
[0:v]crop=1352:1014:0:0,$pre,scale=$w:$h,$(label '4DGaussians')[a];\
[1:v]crop=1352:1014:0:0,$pre,scale=$w:$h,$(label '4DGS native-4D')[b];\
[2:v]crop=1352:1014:0:0,$pre,scale=$w:$h,$(label 'Spacetime Gaussians')[c];\
[g][a][b][c]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0"
}

# MP4: the whole frame, all 300 frames (10 s at 30 fps).
ffmpeg -v error -y -i "$WU" -i "$FUDAN" -i "$STG" \
  -filter_complex "$(grid null 960 720)" \
  -c:v libx264 -pix_fmt yuv420p -crf 26 -preset slow -movflags +faststart \
  "$OUT/${SCENE}_gt_vs_methods.mp4"

# GIF: a crop around the moving part, 3.5 s from t = 3 s, 10 fps, one shared palette.
ffmpeg -v error -y -ss 3 -t 3.5 -i "$WU" -ss 3 -t 3.5 -i "$FUDAN" -ss 3 -t 3.5 -i "$STG" \
  -filter_complex "$(grid "crop=$CROP" 400 300),fps=10,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4" \
  "$OUT/${SCENE}_gt_vs_methods.gif"

ls -la "$OUT"
