# Processing chain

See the [data access guide](DATA_ACCESS.md) for scans and references and the [preprocessing README](README.md) for commands.

| Stage | Input → output | Study source | Command or resource |
|---|---|---|---|
| Participant preparation | Structural, resting-state and diffusion MRI → cortical surfaces, registered time series, diffusion data and transforms | HCP S1200, CHCP or ADNI cohort processing | [Cohort data and pipelines](DATA_ACCESS.md) |
| Group reference | HCP PTN MSMAll d100 group ICA → 47 reference maps | `groupICA_3T_HCP1200_MSMAll_d100.ica/melodic_IC.dscalar.nii`, one-based components 1–41, 43–45, 47, 48 and 60 | Workbench command below and [reference maps](references/) |
| Resting-state filtering | Clean CIFTI and midthickness surfaces → filtered, smoothed time series | HCP and CHCP `cifti_filter_smooth_sub.m`, `filter_chunk.m` | `features.py filter` → BRANT filter → Workbench smoothing |
| Individual networks from CIFTI | Filtered scan and dense reference → 47 maps per hemisphere at 32k | CHCP [GIG-ICA driver](historical/CHCP/extract_idv_IC_gigica.m) | `features.py ica --series` → [GIG-ICA kernel](matlab/GIG_GIGICA.m) → cortical extraction |
| Individual networks from GIFTI | Two filtered hemisphere metrics and paired references → 47 maps per hemisphere at 32k | ADNI [GIG-ICA driver](historical/ADNI/extract_idv_IC_gigica.m) | `features.py ica --left ... --right ...` → joint GIG-ICA → left/right metrics |
| Vertex connectivity | White and pial surfaces, seed metric, mask and bedpostX samples → matrix2 and voxel lookup on a 5 mm grid | HCP `finger_print_batch_gpu.sh` | [track.sh](track.sh) |
| Individual tract maps | bedpostX dyads → 72 TractSeg maps on the matrix2 target grid | CHCP `extract_idv_tract.sh`, `extract_dti_feat.m` | [bundle_maps.sh](bundle_maps.sh) |
| ADNI registered tract maps | 72-bundle group template and participant warp → aligned bundle maps and resliced lookup | ADNI `1_2_registrate_tract_reg.sh`, `extract_dti_feat.m` | [adni_warp.sh](adni_warp.sh) → [adni_reslice.m](matlab/adni_reslice.m) |
| Tract aggregation | Aligned bundle maps, matrix2 and voxel lookup → 41 maps per hemisphere at 32k | [CHCP driver](historical/CHCP/extract_dti_feat.m) and [ADNI driver](historical/ADNI/extract_dti_feat.m) | `features.py tract` applies the [channel order](channels.tsv), weighted mean and `log1p` |
| Surface registration | MSMSulc 32k metric → native surface → MSMAll 32k metric | `MSMAll_dedrift.sh` | `surface.sh msm` uses area-corrected resampling and the native cortical ROI |
| Model grid | MSMAll 32k metric → 40,962-vertex metric | `1_1_feature_concat_resample40k.sh` | `surface.sh 40k` uses barycentric interpolation |
| Model input | 47 resting-state and 41 diffusion maps per hemisphere → synthesized task contrasts and individual parcellations | [TS-AI data loader](../TS_AI/dataset.py) | [Model](../TS_AI/model.py) |

### Reconstruct the dense reference from the official group product

After obtaining the HCP S1200 100-dimensional group ICA file, set `GROUP100` to its filename and run:

```bash
wb_command -cifti-merge rebuilt_47.dscalar.nii -cifti "$GROUP100" \
  -column 1 -up-to 41 -column 43 -column 44 -column 45 \
  -column 47 -column 48 -column 60
```
