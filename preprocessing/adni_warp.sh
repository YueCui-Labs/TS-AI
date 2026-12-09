#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 5 ]]; then
  echo "Usage: bash adni_warp.sh GROUP72_2MM SUBJECT_MASK MATRIX2_LOOKUP STANDARD_TO_ACPC_WARP NEW_OUTPUT_DIR" >&2
  exit 2
fi
template=$1
mask=$2
lookup=$3
warp=$4
out=$5
mkdir -p "$out"
export FSLOUTPUTTYPE=NIFTI_GZ
flirt -in "$mask" -ref "$lookup" -out "$out/mask_5mm.nii.gz" -applyisoxfm 5
applywarp -i "$template" -r "$out/mask_5mm.nii.gz" -o "$out/bundles_reg_5mm.nii.gz" -w "$warp"
