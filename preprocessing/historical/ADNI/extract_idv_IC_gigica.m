% Sanitized study driver. See historical/README.md for paths and dependencies.
function extract_idv_IC_gigica()

rfMRI_dir = getenv('TSAI_SERIES_ROOT');
sub_list_file = getenv('TSAI_SUBJECT_LIST');
ICdir = getenv('TSAI_OUTPUT_ROOT');

mkdir(ICdir);

gIC_file_L = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'references', 'groupICA_d100_47.L.32k_fs_LR.func.gii');
gIC_file_L=gifti(gIC_file_L);
gIC_L=gIC_file_L.cdata; % 91282 x ICs
gIC_file_R = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'references', 'groupICA_d100_47.R.32k_fs_LR.func.gii');
gIC_file_R=gifti(gIC_file_R);
gIC_R=gIC_file_R.cdata; % 91282 x ICs
gIC = [gIC_L; gIC_R];
size(gIC)

meangIC = mean(gIC, 2);
size(meangIC)
all_vert_num = 32492;

sub_list=textscan(fopen(sub_list_file),'%s');
sub_list = sub_list{1};
sub_num=length(sub_list);

for s=1:sub_num
    tic
    sub=sub_list{s};
    disp([int2str(s), ' ', sub]);

    if ~exist(fullfile(ICdir, sub))
        mkdir(fullfile(ICdir, sub))
    end

    idv_IC_file_L = fullfile(ICdir, sub, 'idv_scan1_gig_ICd100_47.L.32k_fs_LR.func.gii');
    idv_IC_file_R = fullfile(ICdir, sub, 'idv_scan1_gig_ICd100_47.R.32k_fs_LR.func.gii');

    if exist(idv_IC_file_L) && exist(idv_IC_file_R)
        continue
    end

   func_ts_L=fullfile(rfMRI_dir, sub, 'rfMRI', [sub, '.L.filtered_func_data_filter_smooth_FWHM4.32k_fs_LR.func.gii']);
   func_ts_R=fullfile(rfMRI_dir, sub, 'rfMRI', [sub, '.R.filtered_func_data_filter_smooth_FWHM4.32k_fs_LR.func.gii']);

    if ~exist(func_ts_L) || ~exist(func_ts_R); continue; end

    try
        func_ts_L=gifti(func_ts_L);
        func_ts_L=func_ts_L.cdata; % 32k x ts

        func_ts_R=gifti(func_ts_R);
        func_ts_R=func_ts_R.cdata; % 32k x ts

        func_ts = [func_ts_L; func_ts_R];

    catch exception
        fprintf('reading cifti error\n');
        continue
    end

    func_ts(meangIC==0,:) = 0;
    size(func_ts)

    nannum=1;
    while nannum >0
        [idvIC, ~] = GIG_GIGICA(func_ts',gIC');
        idvIC = idvIC';
        nannum = sum(isnan(idvIC(:)));
    end

    size(idvIC);

    mkdir(fullfile(ICdir, sub));

    save(gifti(idvIC(1:all_vert_num,:)), idv_IC_file_L);
    save(gifti(idvIC(1+all_vert_num:end,:)), idv_IC_file_R);

    toc;
end
