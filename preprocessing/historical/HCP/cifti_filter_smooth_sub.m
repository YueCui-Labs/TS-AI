% Sanitized study driver. See historical/README.md for paths and dependencies.
function cifti_filter_smooth_sub(sub_list_file, trt)

    wb_command='wb_command';

spath = getenv('TSAI_STRUCTURAL_ROOT');
dpath = getenv('TSAI_SERIES_ROOT');
opath = getenv('TSAI_FILTER_ROOT');
    mkdir(fullfile(opath));

    fMRIName={'rfMRI_REST1_LR','rfMRI_REST1_RL','rfMRI_REST2_LR','rfMRI_REST2_RL'};

    filter_lower=0.01;
    filter_upper=0.1;
    filter_tr=0.71; % CHCP
    sigma=num2str(4/2.3548);

    sub_list=textscan(fopen(sub_list_file),'%s');
    sub_list = sub_list{1};
    sub_num=length(sub_list);

    for s=1:sub_num
        sub=sub_list{s};
        disp(sub);

        sufl=fullfile(spath, sub, 'T1w', 'fsaverage_LR32k', [sub, '.L.midthickness.32k_fs_LR.surf.gii']);
        sufr=fullfile(spath, sub, 'T1w', 'fsaverage_LR32k', [sub, '.R.midthickness.32k_fs_LR.surf.gii']);

        for j=1:length(fMRIName)

            raw_file=fullfile(dpath, sub, [fMRIName{j},'_Atlas_MSMAll_hp2000_clean.dtseries.nii']);
            filter_file=fullfile(opath, sub, [fMRIName{j},'_Atlas_MSMAll_hp2000_clean_filter.dtseries.nii']);
            smooth_file=fullfile(opath, sub, [fMRIName{j},'_Atlas_MSMAll_hp2000_clean_filter_smooth_FWHM4.dtseries.nii']);

            if exist(smooth_file); continue; end
            if ~exist(raw_file); disp([sub,' ',fMRIName{j}, ' not exist']); continue; end

            mkdir(fullfile(opath, sub, fMRIName{j}));

            cifti_st=ciftiopen(raw_file, wb_command, 0);
            re_out=cifti_st.cdata;

            df_out = filter_chunk(re_out', filter_lower, filter_upper, filter_tr) ;
            cifti_st.cdata=df_out';
            ciftisave(cifti_st,filter_file,wb_command, 0);

            command_line=[wb_command,' -cifti-smoothing ', filter_file, ' ', sigma, ' ',sigma , ' COLUMN ' ,smooth_file ,' -left-surface ',sufl,' -right-surface ',sufr];
            system(command_line);
        end

end
