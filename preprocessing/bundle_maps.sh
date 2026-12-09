#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "Usage: bash bundle_maps.sh BEDPOSTX_DYADS1 MATRIX2_LOOKUP OUTPUT_DIR" >&2
  exit 2
fi
dyads=$1
lookup=$2
out=$3
export FSLOUTPUTTYPE=NIFTI_GZ
mkdir -p "$out"
TractSeg -i "$dyads" -o "$out" --single_output_file --preview
flirt -in "$out/bundle_segmentations.nii.gz" -ref "$lookup" \
  -out "$out/bundle_segmentations_5mm.nii.gz" -applyisoxfm 5
