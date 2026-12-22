setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
if isequal(argv(), {'rank'})
    data = fileread('calibration.json');
    finite = nirs4all.calibrate('model.n4a', data, 'coverages', 0.92, ...
        'smallSamplePolicy', 'error', 'archive', 'octave-finite.n4a');
    refusal = '';
    try
        nirs4all.calibrate('model.n4a', data, 'coverages', 0.93, ...
            'smallSamplePolicy', 'error', 'archive', 'octave-refused.n4a');
    catch err
        refusal = err.message;
    end
    assert(~isempty(refusal) && exist('octave-finite.n4a', 'file') && ~exist('octave-refused.n4a', 'file'));
    file = fopen('octave.json', 'w');
    fprintf(file, '{"native":%s,"refusal":%s}', finite.native_json, jsonencode(refusal));
    assert(fclose(file) == 0);
    return;
end
model = nirs4all.loadCalibrated('calibrated.n4a');
input = jsondecode(fileread('input.json'));
ids = input.sample_ids;
prediction = nirs4all.predictCalibrated(model, input.x, ids);
result = struct('prediction', prediction);
if isfield(input, 'y')
    result.metrics = nirs4all.conformalMetrics(model, prediction, input.y, ids);
    refused = '';
    try
        nirs4all.conformalMetrics(model, prediction, input.y, flipud(ids));
    catch err
        assert(~isempty(strfind(err.message, 'identities')), err.message);
        refused = 'identities';
    end
    assert(~isempty(refused));
    result.refused = refused;
end
file = fopen('octave.json', 'w');
fputs(file, jsonencode(result));
assert(fclose(file) == 0);
