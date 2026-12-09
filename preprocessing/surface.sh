#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
usage() {
  echo "Usage: bash surface.sh msm SUBJECT_ROOT SUBJECT_ID HEMI INPUT32 OUTPUT32" >&2
  echo "       bash surface.sh 40k INPUT32 OUTPUT40" >&2
  exit 2
}
[[ $# -ge 1 ]] || usage
mode=$1
shift
case "$mode" in
  msm)
    [[ $# -eq 5 ]] || usage
    subject=$1
    id=$2
    hemi=$3
    input=$4
    output=$5
    [[ $hemi == L || $hemi == R ]] || usage
    native="$subject/MNINonLinear/Native/$id.$hemi"
    low="$subject/MNINonLinear/fsaverage_LR32k/$id.$hemi"
    t1native="$subject/T1w/Native/$id.$hemi"
    t1low="$subject/T1w/fsaverage_LR32k/$id.$hemi"
    tmp=$(mktemp -d)
    trap 'rm -f "$tmp/native.func.gii"; rmdir "$tmp"' EXIT
    wb_command -metric-resample "$input" "$low.sphere.32k_fs_LR.surf.gii" \
      "$native.sphere.MSMSulc.native.surf.gii" ADAP_BARY_AREA "$tmp/native.func.gii" \
      -area-surfs "$t1low.midthickness.32k_fs_LR.surf.gii" "$t1native.midthickness.native.surf.gii"
    wb_command -metric-resample "$tmp/native.func.gii" "$native.sphere.MSMAll.native.surf.gii" \
      "$low.sphere.32k_fs_LR.surf.gii" ADAP_BARY_AREA "$output" \
      -area-surfs "$t1native.midthickness.native.surf.gii" "$t1low.midthickness_MSMAll.32k_fs_LR.surf.gii" \
      -current-roi "$native.roi.native.shape.gii"
    ;;
  40k)
    [[ $# -eq 2 ]] || usage
    wb_command -metric-resample "$1" "$root/../TS_AI/neigh_indices/fs_LR-deformed_to-fsaverage.L.sphere.32k_fs_LR.surf.gii" \
      "$root/../TS_AI/neigh_indices/Sphere.40k.surf.gii" BARYCENTRIC "$2"
    ;;
  *) usage ;;
esac
