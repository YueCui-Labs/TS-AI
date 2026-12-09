# Historical MATLAB drivers

These six files preserve the study drivers used to filter time series, estimate individual components and calculate tract features. The cohort directories have identically named functions with different input conventions. Put only one cohort directory on the MATLAB path at a time. For new processing, follow the commands in the [main README](../README.md).

| Cohort | Scripts | Processing steps |
|---|---|---|
| HCP | [Filter and smooth](HCP/cifti_filter_smooth_sub.m) | Lists the four LR/RL resting-state series and reads the MSMAll-clean inputs. |
| CHCP | [Filter and smooth](CHCP/cifti_filter_smooth_sub.m), [GIG-ICA](CHCP/extract_idv_IC_gigica.m), [tract aggregation](CHCP/extract_dti_feat.m) | REST1_AP extraction, dense-grayordinate GIG-ICA, cortex indexing, 5 mm lookup and bilateral 72-to-41 calculation. |
| ADNI | [GIG-ICA](ADNI/extract_idv_IC_gigica.m), [tract aggregation](ADNI/extract_dti_feat.m) | Paired surface inputs, joint estimation, and the registered-bundle route with NIfTI reslicing. |

The diffusion drivers write intermediate files in the input directory. Run them in a writable working directory.

The two ICA drivers read `TSAI_SUBJECT_LIST` (one participant directory name per line), `TSAI_SERIES_ROOT` and `TSAI_OUTPUT_ROOT`. The filter drivers take their subject list as an argument and use `TSAI_SERIES_ROOT` and `TSAI_FILTER_ROOT`. The HCP filter also uses `TSAI_STRUCTURAL_ROOT`. Supply cohort-specific roots directly. The CHCP diffusion driver uses `TSAI_BUNDLE_ROOT`, `TSAI_TRACKING_ROOT` and `TSAI_OUTPUT_ROOT`. The ADNI diffusion driver takes its input root as an argument and uses `TSAI_OUTPUT_ROOT` for participant outputs.

Add the package's `matlab/` directory for the shared filter and GIG-ICA kernel. Legacy function dependencies include BRANT, MATLAB GIfTI (`gifti`), cifti-matlab (`cifti_read`), CIFTI MATLAB compatibility routines (`ciftiopen` and `ciftisave` supporting the argument lists in the filters), the NIfTI toolbox (`load_untouch_nii`, `load_nii`, `reslice_nii`), FSL FLIRT and Workbench. The portable commands and dependency table are in the [main README](../README.md).
