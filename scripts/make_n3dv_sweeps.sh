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
# full orbit has nothing to reconstruct. That path passes through the real camera positions,
# which do not lie on a smooth curve, so the raw videos jump from frame to frame: the motion
# is stabilised (ffmpeg vid.stab), with the corrections computed once on the Spacetime
# Gaussians video and applied identically to the three methods, and the time-frozen part
# is slowed down by 1.5x. Needs ffmpeg with drawtext and vid.stab.
set -euo pipefail
WU=$1; FUDAN=$2; STG=$3; OUT=$4
FONT=${FONT:-$(fc-match -f '%{file}' 'sans:bold')}
W=${W:-640}; H=${H:-480}

label() {  # $1 text, $2 position (top|bottom)
  local y=10; [ "$2" = bottom ] && y="h-th-16"
  echo "drawtext=fontfile=$FONT:text='$1':x=10:y=$y:fontsize=h/16:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=6"
}

TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

part() {  # $1 video name, $2 caption, $3 slow-down factor -> one side-by-side clip on stdout
  local trf="$TMP/$1.trf"
  ( cd "$TMP" && ffmpeg -v error -i "$STG/$1.mp4" -vf "vidstabdetect=shakiness=10:accuracy=15:stepsize=6:result=$1.trf" -f null - )
  local st="vidstabtransform=input=$trf:smoothing=20:optzoom=0:zoom=8:crop=keep:interpol=bicubic,unsharp=5:5:0.6,setpts=$3*PTS"
  ffmpeg -v error -i "$WU/$1.mp4" -i "$FUDAN/$1.mp4" -i "$STG/$1.mp4" -filter_complex \
"[0:v]$st,scale=$W:$H,$(label 4DGaussians top)[a];\
[1:v]$st,scale=$W:$H,$(label '4DGS native-4D' top)[b];\
[2:v]$st,scale=$W:$H,$(label 'Spacetime Gaussians' top)[c];\
[a][b][c]hstack=3,$(label "$2" bottom)" -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p -f mpegts -
}

part rig_sweep "camera sweeping across the rig, scene playing" 1 > "$TMP/a.ts"
part bullet_time "time frozen, camera sweeping across the rig" 1.5 > "$TMP/b.ts"
ffmpeg -v error -y -i "concat:$TMP/a.ts|$TMP/b.ts" -c copy -movflags +faststart "$OUT"
ls -la "$OUT"
