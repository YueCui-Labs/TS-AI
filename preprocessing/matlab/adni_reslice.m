function adni_reslice(tract5mm, lookup5mm, tractOut, lookupOut)
% Match the ADNI extraction driver's NIfTI toolbox reslicing and orientation.
% Supply distinct new .nii paths for both outputs.
if isfile(tractOut) || isfile(lookupOut)
    error('Choose new output files.');
end
reslice_nii(tract5mm, tractOut);
reslice_nii(lookup5mm, lookupOut, '', '', '', 2);
% The original MATLAB extractor reads both with load_nii after reslicing.
% Save the reoriented volumes used by that reader for the Python aggregator.
save_nii(load_nii(tractOut), tractOut);
save_nii(load_nii(lookupOut), lookupOut);
end
