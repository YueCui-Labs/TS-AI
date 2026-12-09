# TS-AI feature preprocessing

Prepare the two inputs used by TS-AI for a single participant: 47 individualized resting-state networks and 41 tract-wise anatomical connectivity maps per hemisphere. The final files use the TS-AI 40k mesh (40,962 vertices). Put all four files in the participant's feature directory:

```text
idv_scan1_gig_ICd100_47_MSMAll.L.40k.func.gii
idv_scan1_gig_ICd100_47_MSMAll.R.40k.func.gii
dti_tract41_MSMAll.L.40k.func.gii
dti_tract41_MSMAll.R.40k.func.gii
```

## Get the data

The [imaging data access guide](DATA_ACCESS.md) lists the download or application portal for each cohort, the packages to select, and the references included in this repository. The [historical MATLAB drivers](historical/README.md) and [processing chain](PROVENANCE.md) document how the study generated each input.

For a new participant, start with their structural surfaces, clean resting-state time series and corrected diffusion data. Run the functional and diffusion workflows below, then align both outputs to the model grid. For existing HCP predictions, use the [released individual parcellations](https://github.com/YueCui-Labs/TS-AI/releases/tag/weights-v1.0.0).

## Installation and dependencies

Use a Linux shell for the complete GPU tracking workflow. The Python feature calculator can also run independently on another OS with the appropriate external tools. Run commands from this directory. Python 3.10+ is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python features.py --help
```

| Dependency | Required for | Setup and checks |
|---|---|---|
| Python, NumPy, SciPy, NiBabel | All `features.py` commands | NumPy handles arrays, SciPy handles sparse matrices and MATLAB v5 interchange, NiBabel handles CIFTI-2, NIfTI and GIFTI. Install with the command above. |
| MATLAB with `-batch` | `ica`, `filter`; historical ADNI reslice | Put `matlab` on PATH or set `MATLAB_BIN` to the executable. The GIG-ICA kernel uses base MATLAB linear algebra. Temporary MATLAB v5 files support arrays smaller than 2 GiB. Provide space in the OS temporary directory and sufficient RAM for dense time series and whitening. [MATLAB](https://www.mathworks.com/products/matlab.html) |
| BRANT | `filter` only | Add the BRANT directories containing `brant_get_intervals` and `brant_Filter_FFT_Butterworth` to MATLAB's startup path (e.g. set `MATLABPATH` before launching Python). Check both with `which` in a fresh MATLAB process. `filter_chunk.m` uses the FFT branch, type 0, and 1,024-column chunks. [BRANT](https://github.com/kbxu/brant) |
| Connectome Workbench | Surface smoothing, MSMAll alignment, 32k→40k | Put `wb_command` on PATH. Required subcommands: `-cifti-smoothing` and `-metric-resample`. Check with `wb_command -version`. [Workbench](https://www.humanconnectome.org/software/connectome-workbench) |
| FSL, including FDT and surface utilities | Tractography, grid alignment and ADNI warp | Source FSL's environment. Check `flirt`, `surf2surf`, `probtrackx2_gpu` and, for ADNI, `applywarp`. Supply bedpostX posterior samples (`merged` basename), brain mask and dyads; fitting bedpostX upstream is required if these are unavailable. Use the GPU binary compatible with your FSL build and NVIDIA driver. Set `PROBTRACKX_BIN` for a differently named executable. [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/) |
| TractSeg and its model weights | Creating individual 72-channel segmentations | Install TractSeg following its release instructions, including its PyTorch/runtime dependencies and pretrained segmentation weights. Make `TractSeg` available on PATH. Use bedpostX dyads as input and select the 72 bundles in TractSeg’s All ordering. [TractSeg installation](https://github.com/MIC-DKFZ/TractSeg) |
| Tools for NIfTI and ANALYZE image | Historical ADNI reslice only | Add the MATLAB NIfTI toolbox providing `reslice_nii`, `load_nii` and `save_nii` to the MATLAB path. [NIfTI toolbox](https://www.mathworks.com/matlabcentral/fileexchange/8797-tools-for-nifti-and-analyze-image) |
| Bash and standard Unix utilities | Shell entry points | Bash, `mkdir`, `dirname`, `mktemp`, `rm` and `rmdir`. |

The public adapters use NiBabel for cortical vertex indices and file I/O. The original extraction drivers used cifti-matlab, the MATLAB GIfTI toolbox and the MATLAB NIfTI toolbox. Use the latter for the ADNI reslice above. [cifti-matlab](https://github.com/Washington-University/cifti-matlab) · [GIfTI toolbox](https://github.com/gllmflndn/gifti)

## 1. Prepare the resting-state features

Examples use shell variables for paths to one participant's data. Set the variables to your own files. `OUT` is the feature directory for that participant. Use a new output directory when changing a scan or protocol.

```bash
OUT=features/sub-example
mkdir -p "$OUT"
python features.py filter --series "$CLEAN_SERIES" \
  --left-surface "$MID_L" --right-surface "$MID_R" \
  --output "$OUT/scan1_filtered_smoothed.dtseries.nii"
```

The input is a FIX-cleaned or equivalently preprocessed dense time series. Filtering uses 0.01–0.1 Hz, followed by 4 mm FWHM smoothing with sigma = 4/2.3548. The filter reads TR in seconds from the CIFTI header; `--tr SECONDS` explicitly overrides it. Use matching midthickness surfaces. If starting from a series already filtered and smoothed, pass it directly to the next step.

```bash
# Dense CIFTI already in MSMAll space (HCP route)
python features.py ica --series "$OUT/scan1_filtered_smoothed.dtseries.nii" \
  --space _MSMAll --outdir "$OUT"

# CHCP scan in its original 32k registration
python features.py ica --series "$CHCP_FILTERED_SERIES" --outdir "$OUT"

# ADNI: paired, filtered, smoothed surface metrics
python features.py ica --left "$ADNI_L" --right "$ADNI_R" --outdir "$OUT"
```

Each invocation produces two 32,492 × 47 metrics. Choose one route per participant. In the dense-series route all grayordinates enter GIG-ICA; only after fitting are the cortical rows mapped onto their original hemisphere vertices. The CIFTI brain-model axis must match the reference. In ADNI the script stacks both hemispheres, zeros time series where the mean reference is zero, fits a single joint GIG-ICA and splits the estimated maps. Use `--space _MSMAll` for input already registered to MSMAll.

## 2. Prepare the diffusion features

Start with corrected, coregistered diffusion and structural inputs. The TS-AI paper describes HCP denoising, eddy and susceptibility correction, diffusion-to-structural registration and bedpostX orientation estimation before tracking. The tracking script assumes white/pial surfaces, seed reference, mask and bedpostX samples already share the coordinate conventions expected by FSL. Apply the correct subject transforms upstream if your inputs are in different spaces.

```bash
# Example for L; repeat with R surfaces, R seed metric and a separate TRACK_R.
bash track.sh "$WHITE_L" "$PIAL_L" references/fsaverage.L.wholebrain.BNA_surface.32k_fs_LR.func.gii \
  "$T1_SEEDREF" "$BEDPOST_MERGED_PREFIX" "$DIFFUSION_MASK" 5 0 "$TRACK_L"

# Individual bundle route; place TractSeg maps on the matrix2 target grid.
bash bundle_maps.sh "$DYADS1" "$TRACK_L/lookup_tractspace_fdt_matrix2.nii.gz" "$BUNDLES"
```

`track.sh` uses 5,000 samples per seed, 0.5 mm steps, 2,000 maximum steps, curvature threshold 0.2, loop checking, a pial stop surface and matrix2 output. Use a **5 mm** isotropic target for these TS-AI features. FSL writes `fdt_matrix2.dot` and `lookup_tractspace_fdt_matrix2.nii.gz` in each tracking directory. The lookup assigns one-based matrix columns to target voxels.

```bash
for H in L R; do
  if [ "$H" = L ]; then TRACK="$TRACK_L"; else TRACK="$TRACK_R"; fi
  python features.py tract --hemi "$H" \
    --bundles "$BUNDLES/bundle_segmentations_5mm.nii.gz" \
    --lookup "$TRACK/lookup_tractspace_fdt_matrix2.nii.gz" \
    --matrix "$TRACK/fdt_matrix2.dot" \
    --output "$OUT/dti_tract41.$H.32k_fs_LR.func.gii"
done
```

Use the lookup paired with the connectivity matrix. Use a shared lookup only when the voxel ordering matches across hemispheres. Regenerate the aligned bundle grid for the right lookup if its grid differs. For a MATLAB v5 sparse matrix, pass its `.mat` file containing `conn_sp`. For masked tracking with fewer than 32,492 matrix rows, also pass `--vertices FILE`: one **zero-based original surface vertex index per matrix row**, in seed order. Obtain this mapping from the actual tracking seed definition.

For each hemisphere, select its 31 lateralized bundles plus 10 shared bundles. At vertex v and bundle b the extractor calculates:

```text
feature[v,b] = log1p(sum_j connectivity[v,j] * bundle_weight[j,b] / sum_j bundle_weight[j,b])
```

The sum runs over lookup voxels. The exact 41 output columns are in [channels.tsv](channels.tsv).

### ADNI registered-bundle route

The ADNI registered-bundle route uses `bundle_segmentations_mean_instd2mm.nii.gz`, a 72-channel group template, and the participant's standard-to-ACPC warp. Supply a template with the same tract order.

```bash
bash adni_warp.sh "$GROUP72" "$NODIF_MASK" "$LOOKUP" "$STD_TO_ACPC" "$WARP_OUT"
export TSAI_TRACT5="$WARP_OUT/bundles_reg_5mm.nii.gz" TSAI_LOOKUP="$LOOKUP"
export TSAI_TRACT_RESLICE="$WARP_OUT/bundles_reslice.nii" TSAI_LOOKUP_RESLICE="$WARP_OUT/lookup_reslice.nii"
matlab -batch "addpath('matlab'); adni_reslice(getenv('TSAI_TRACT5'),getenv('TSAI_LOOKUP'),getenv('TSAI_TRACT_RESLICE'),getenv('TSAI_LOOKUP_RESLICE'))"
python features.py tract --hemi L --resliced-lookup --matrix "$TRACK_L/fdt_matrix2.dot" \
  --bundles "$TSAI_TRACT_RESLICE" --lookup "$TSAI_LOOKUP_RESLICE" \
  --output "$OUT/dti_tract41.L.32k_fs_LR.func.gii"
```

Repeat for the right hemisphere using its corresponding matrix and verified lookup order. Use a diffusion grid aligned to the ACPC reference.

## 3. Align and resample

For 32k features in MSMSulc registration, apply the subject's native registration spheres before 40k resampling. `SUBJECT_ROOT` is the directory containing `MNINonLinear` and `T1w`; `SUBJECT_ID` is the matching surface filename prefix. Run this step only for features that still require registration.

```bash
for H in L R; do
  for F in dti_tract41 idv_scan1_gig_ICd100_47; do
    bash surface.sh msm "$SUBJECT_ROOT" "$SUBJECT_ID" "$H" \
      "$OUT/$F.$H.32k_fs_LR.func.gii" "$OUT/${F}_MSMAll.$H.32k_fs_LR.func.gii"
  done
done
```

The first `ADAP_BARY_AREA` resampling maps 32k to native with the MSMSulc sphere and corresponding midthickness areas. The second maps native to MSMAll 32k with the native MSMAll sphere, native ROI and matching midthickness areas. For input derived directly from an MSMAll dense series, proceed directly with the already-aligned 32k file.

```bash
for H in L R; do
  for F in dti_tract41 idv_scan1_gig_ICd100_47; do
    bash surface.sh 40k "$OUT/${F}_MSMAll.$H.32k_fs_LR.func.gii" \
      "$OUT/${F}_MSMAll.$H.40k.func.gii"
  done
done
```

The final operation uses barycentric interpolation. Check each final metric with `wb_command -file-information FILE`. Expect **40,962 vertices** and **41 or 47 maps** in the order documented above. The upstream TS-AI model loads the four hemisphere/feature combinations by filename. Model inference and weights are supplied by the [parent project](https://github.com/YueCui-Labs/TS-AI).

## Reproducibility and attribution

The [processing chain](PROVENANCE.md) lists the inputs, outputs and study scripts for each step. For each run, retain the cohort/release, scan/run, TR, surface registration, bedpostX and TractSeg settings, seed vertex order, target grid and lookup, and software versions. Keep participant-level records with the authorized dataset.

Cite Li et al., *Medical Image Analysis* 97 (2024), 103297, and the methods used in your run. The GIG-ICA kernel retains its upstream copyright and license in `matlab/GIG_GIGICA.m`. The [repository license](../LICENSE) applies to the TS-AI project code. External tools and data retain their original terms. [TS-AI](https://doi.org/10.1016/j.media.2024.103297) · [GIG-ICA](https://doi.org/10.1016/j.neuroimage.2012.11.008) · [TractSeg](https://doi.org/10.1016/j.neuroimage.2018.07.070)
