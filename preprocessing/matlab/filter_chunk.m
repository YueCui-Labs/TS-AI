function fil_calc = filter_chunk(vol_calc, filter_lower, filter_upper, filter_tr)

int_array = brant_get_intervals(1, size(vol_calc, 2), 1024);
fil_calc = zeros(size(vol_calc), 'single');
for n = 1:size(int_array, 1)
    ind_vec = int_array(n, 1):int_array(n, 2);
    fil_calc(:, ind_vec) = brant_Filter_FFT_Butterworth(vol_calc(:, ind_vec), filter_lower, filter_upper, 1 / filter_tr, 0);
end
end