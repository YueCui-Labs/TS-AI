% Sanitized study driver. See historical/README.md for paths and dependencies.
function extract_idv_IC_gigica()

session_list={'rfMRI_REST1_AP'};

rfMRI_dir = getenv('TSAI_SERIES_ROOT');

sub_list_file = getenv('TSAI_SUBJECT_LIST');

ICdir = getenv('TSAI_OUTPUT_ROOT');

load(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), '..', 'validation', 'cifti_vert_LR.mat'));
all_vert_num=32492;

gIC_file = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'references', 'groupICA_d100_47.dscalar.nii');
gIC_file_st=cifti_read(gIC_file);
gIC=gIC_file_st.cdata; % 91282 x ICs

sub_list=textscan(fopen(sub_list_file),'%s');
sub_list = sub_list{1};
sub_num=length(sub_list);

for s=1:sub_num
    tic
    sub=sub_list{s};
    disp([int2str(s), ' ', sub]);

    if ~exist(fullfile(ICdir, sub))
        mkdir(fullfile(ICdir, sub));
    end
    idv_IC_file_L = fullfile(ICdir, sub, 'idv_scan1_gig_ICd100_47.L.32k_fs_LR.func.gii');
    idv_IC_file_R = fullfile(ICdir, sub, 'idv_scan1_gig_ICd100_47.R.32k_fs_LR.func.gii');

    if exist(idv_IC_file_L) && exist(idv_IC_file_R)
        continue
    end

    func_ts=[];
    for ff=1:length(session_list)

        session=session_list{ff};
        func_ts_file=fullfile(rfMRI_dir, sub, session, [session, '_Atlas_hp2000_clean_filter_smooth_FWHM4.dtseries.nii']);

        if ~exist(func_ts_file); continue; end

        try
            function_ts_st=cifti_read(func_ts_file);
            cdata=function_ts_st.cdata; % 91282 x ts

            func_ts = [func_ts, cdata];
        catch exception
            fprintf('reading cifti error: %s\n', func_ts_file);
        end
    end

    if size(func_ts,1) == 0
        continue
    end

    [idvIC, ~] = GIG_GIGICA(func_ts',gIC');
    idvIC = idvIC';

    mkdir(fullfile(ICdir, sub));

    all_vert_ts_L = zeros(all_vert_num, size(idvIC,2),'single');
    all_vert_ts_L(1+vertlist_L,:) = idvIC(start_L:start_L+count_L-1,:);
    save(gifti(all_vert_ts_L), idv_IC_file_L);

    all_vert_ts_R = zeros(all_vert_num, size(idvIC,2),'single');
    all_vert_ts_R(1+vertlist_R,:) = idvIC(start_R:start_R+count_R-1,:);
    save(gifti(all_vert_ts_R), idv_IC_file_R);

    toc;
end
