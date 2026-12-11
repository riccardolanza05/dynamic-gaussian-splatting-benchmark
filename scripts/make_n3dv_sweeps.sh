#!/usr/bin/env bash
# Build the camera-sweep comparison of one N3DV scene: the three methods side by side,
# first moving the camera across the rig while the scene plays (rig_sweep.mp4), then
# moving it with time frozen at the middle of the sequence (bullet_time.mp4).
#
#   scripts/make_n3dv_sweeps.sh <4dgaussians_videos_dir> <4dgs_native4d_videos_dir> <spacetime_videos_dir> <out.mp4>
#
# Each directory is the videos/ folder written at the end of a Protocol A run (also inside
# the run archives of the GitHub release). The camera paths are the same for the three
# methods and stay within the span of the rig: N3DV cameras all face the same way, so a
# full orbit has nothing to reconstruct. Needs ffmpeg with drawtext.
set -euo pipefail
WU=$1; FUDAN=$2; STG=$3; OUT=$4
FONT=${FONT:-$(fc-match -f '%{file}' 'sans:bold')}
W=${W:-640}; H=${H:-480}

label() {  # $1 text, $2 position (top|bottom)
  local y=10; [ "$2" = bottom ] && y="h-th-16"
  echo "drawtext=fontfile=$FONT:text='$1':x=10:y=$y:fontsize=h/16:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6"
}

part() {  # $1 video name, $2 caption -> one side-by-side clip on stdout
  ffmpeg -v error -i "$WU/$1.mp4" -i "$FUDAN/$1.mp4" -i "$STG/$1.mp4" -filter_complex \
"[0:v]scale=$W:$H,$(label 4DGaussians top)[a];\
[1:v]scale=$W:$H,$(label '4DGS native-4D' top)[b];\
[2:v]scale=$W:$H,$(label 'Spacetime Gaussians' top)[c];\
[a][b][c]hstack=3,$(label "$2" bottom)" -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p -f mpegts -
}

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
part rig_sweep "camera sweeping across the rig, scene playing" > "$TMP/a.ts"
part bullet_time "time frozen, camera sweeping across the rig" > "$TMP/b.ts"
ffmpeg -v error -y -i "concat:$TMP/a.ts|$TMP/b.ts" -c copy -movflags +faststart "$OUT"
ls -la "$OUT"
