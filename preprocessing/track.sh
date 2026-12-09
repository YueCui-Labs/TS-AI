#!/usr/bin/env bash
# One subject and hemisphere in native diffusion/structural alignment.
set -euo pipefail
if [[ $# -ne 9 ]]; then
  echo "Usage: bash track.sh WHITE PIAL SEED_METRIC T1_REFERENCE BEDPOST_PREFIX MASK GRID_MM GPU_ID OUTPUT_DIR" >&2
  exit 2
fi
white=$1
pial=$2
seed_metric=$3
seedref=$4
samples=$5
mask=$6
grid=$7
gpu=$8
out=$9
case "$grid" in 3|5) ;; *) echo "Choose the 3 or 5 mm protocol." >&2; exit 2;; esac
if [[ -e "$out" ]]; then echo "Choose a new tracking output directory." >&2; exit 1; fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd)
export FSLOUTPUTTYPE=NIFTI_GZ
flirt -in "$mask" -ref "$mask" -out "$out/target.nii.gz" -applyisoxfm "$grid" -interp nearestneighbour
surf2surf -i "$white" -o "$out/seed.asc" --outputtype=ASCII --values="$seed_metric"
surf2surf -i "$pial" -o "$out/pial.asc" --outputtype=ASCII --values=1
printf '%s\n' "$out/pial.asc" > "$out/stop.txt"
CUDA_VISIBLE_DEVICES="$gpu" "${PROBTRACKX_BIN:-probtrackx2_gpu}" \
  --samples="$samples" --mask="$mask" --seedref="$seedref" -P 5000 \
  --loopcheck --forcedir -x "$out/seed.asc" --omatrix2 --target2="$out/target.nii.gz" \
  --dir="$out" --opd --stop="$out/stop.txt" -l -c 0.2 -S 2000 --steplength=0.5
