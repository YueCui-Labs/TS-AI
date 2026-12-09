% Sanitized study driver. See historical/README.md for paths and dependencies.
function extract_dti_feat(sub_list_file, base_dir, ddset)

out_dir = getenv('TSAI_OUTPUT_ROOT');

all_vert_num=32492;

sub_list=textscan(fopen(sub_list_file),'%s');
sub_list = sub_list{1};
sub_num=length(sub_list);

tract_left = int32([ 0,  2,  4,  5,  6,  7,  8,  9, 10, 11, 12, 14, 16, 18, 20, 22, 24,...
                    26, 28, 29, 31, 33, 35, 37, 39, 41, 43, 45, 46, 48, 50, 52, 54, 56,...
                    58, 60, 62, 64, 66, 68, 70] + 1);  % 41

tract_right = int32([ 1,  3,  4,  5,  6,  7,  8,  9, 10, 11, 13, 15, 17, 19, 21, 23, 25,...
                     27, 28, 30, 32, 34, 36, 38, 40, 42, 44, 45, 47, 49, 51, 53, 55, 57,...
                     59, 61, 63, 65, 67, 69, 71] + 1);  % 41

for s=1:sub_num
    tic
    sub=sub_list{s};
    disp([int2str(s), ' ', sub]);

    tract_raw_file = fullfile(base_dir, sub, 'T1w/tract_bpx/bundle_segmentations_reg.nii.gz');

    lookup_file = fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_L_5mm/lookup_tractspace_fdt_matrix2.nii.gz');
    lookup_file_new = fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_L_5mm/lookup_tractspace_fdt_matrix2_reslice.nii.gz');

    if ~exist(lookup_file)
        continue
    end

    tract_file = fullfile(base_dir, sub, 'T1w/tract_bpx/bundle_segmentations_reg_5mm.nii.gz');
    tract_file_new = fullfile(base_dir, sub, 'T1w/tract_bpx/bundle_segmentations_reg_5mm_reslice.nii.gz');

    if ~exist(tract_file)
    [status, output] = system(sprintf('flirt -in %s -ref %s -out %s -applyisoxfm 5', tract_raw_file, lookup_file, tract_file));
        if ~exist(tract_file)
            continue
        end
    end

    if ~exist(tract_file_new)
        reslice_nii(tract_file, tract_file_new);
    end

    if ~exist(lookup_file_new)
        reslice_nii(lookup_file, lookup_file_new, '', '', '', 2);
    end

    tract = load_nii(tract_file_new);
    tract = tract.img;  % (x,y,z,T)
    [X,Y,Z,Tn] = size(tract);

    lookup = load_nii(lookup_file_new);
    lookup = lookup.img;  % (x,y,z)

    mesh_tt_L = zeros(max(lookup(:)), 41);  % #MESH x Tn
    mesh_tt_R = zeros(max(lookup(:)), 41);  % #MESH x Tn
    for x=1:X
        for y=1:Y
            for z=1:Z
                ind = lookup(x,y,z);
                if ind>0
                    mesh_tt_L(ind,:) = tract(x,y,z,tract_left);
                    mesh_tt_R(ind,:) = tract(x,y,z,tract_right);
                end
            end
        end
    end

    try
        if exist(fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_L_5mm', 'fdt_matrix2.mat'))
            ana_conn_file = fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_L_5mm', 'fdt_matrix2.mat');
            ana_conn = load(ana_conn_file);
            ana_conn = full(ana_conn.conn_sp); % 29502/29522 x #MESH
        else
            ana_conn_file = fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_L_5mm', 'fdt_matrix2.dot');
            conn_sp = spconvert(load(ana_conn_file));
            save(fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_L_5mm', 'fdt_matrix2.mat'), 'conn_sp');
            ana_conn = full(conn_sp); % 29502/29522 x #MESH
        end

        dti_feat_L = ana_conn * mesh_tt_L ./ sum(mesh_tt_L,1);
        dti_feat_L = log(dti_feat_L+1);  % 32492 x Tn
        size(dti_feat_L)

        mkdir(fullfile(out_dir, sub));
        save(gifti(dti_feat_L),fullfile(out_dir, sub, 'dti_tract41.L.32k_fs_LR.func.gii'));

        if exist(fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_R_5mm', 'fdt_matrix2.mat'))
            ana_conn_file = fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_R_5mm', 'fdt_matrix2.mat');
            ana_conn = load(ana_conn_file);
            ana_conn = full(ana_conn.conn_sp); % 29502/29522 x #MESH
        else
            ana_conn_file = fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_R_5mm', 'fdt_matrix2.dot');
            conn_sp = spconvert(load(ana_conn_file));
            save(fullfile(base_dir, sub, 'T1w/Diffusion/omatrix2_32k_R_5mm', 'fdt_matrix2.mat'), 'conn_sp');
            ana_conn = full(conn_sp); % 29502/29522 x #MESH
        end

        dti_feat_R = ana_conn * mesh_tt_R ./ sum(mesh_tt_R,1);
        dti_feat_R = log(dti_feat_R+1);  % 32492 x Tn
        size(dti_feat_R)

        save(gifti(dti_feat_R),fullfile(out_dir, sub, 'dti_tract41.R.32k_fs_LR.func.gii'));
    catch
        warning([sub, ' failed']);
    end

    toc;
end
