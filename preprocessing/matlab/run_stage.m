function run_stage()
% File transport between the Python CLI and the MATLAB kernels.
job = load('input.mat');
switch strtrim(getenv('TSAI_STAGE'))
    case 'ica'
        [result, ~] = GIG_GIGICA(job.timeseries, job.reference);
        if any(~isfinite(result(:)))
            error('GIG-ICA produced nonfinite values. Check the reference and signal variance.');
        end
    case 'filter'
        result = filter_chunk(job.timeseries, 0.01, 0.1, job.tr);
    otherwise
        error('Unknown processing stage.');
end
save('result.mat', 'result', '-v7');
end
