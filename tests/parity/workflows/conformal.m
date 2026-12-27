1; % A script with a function.
function text = member(answer, name)
[texts, names] = nirs4all.internal.parts(answer); text = texts{strcmp(names, name)};
end
setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
save = @(text) nirs4all.internal.writeBytes('octave.json', unicode2native(text, 'UTF-8')); json = @nirs4all.nativeJSON;
if isequal(argv(), {'rank'})
    calibrate = @(coverage, archive) nirs4all.command('conformal-calibrate', struct('input', 'calibration.json', 'archive', 'model.n4a', 'destination', archive, ...
        'methodsLibrary', getenv('N4M_LIBRARY_PATH'), 'sourceId', 'spectra', 'runId', 'conformal:rank', 'smallSamplePolicy', '"error"', 'coverages', sprintf('[%g]', coverage)));
    finite = calibrate(0.92, 'octave-finite.n4a'); refusal = '';
    try, calibrate(0.93, 'octave-refused.n4a'); catch err, refusal = err.message; end
    assert(~isempty(refusal) && exist('octave-finite.n4a', 'file') && ~exist('octave-refused.n4a', 'file'));
    save(sprintf('{"calibration":%s,"refusal":%s}', member(json(finite), 'calibration'), jsonencode(refusal)));
    return;
end
input = jsondecode(fileread('input.json')); ids = input.sample_ids;
prediction = nirs4all.command('conformal-predict', struct('archive', 'calibrated.n4a', 'methodsLibrary', getenv('N4M_LIBRARY_PATH'), 'runId', 'conformal:octave'), ...
    struct('x', input.x, 'sample_ids', {ids}));
result = ['{"prediction":' json(prediction)];
if isfield(input, 'y')
    % The calibration is signed: it goes back as the text that Core wrote.
    calibration = member(json(nirs4all.command('conformal-load', struct('archive', 'calibrated.n4a'))), 'calibration');
    intervals = member(json(prediction), 'interval_block');
    measure = @(ids) nirs4all.command('conformal-metrics', struct(), sprintf('{"calibration":%s,"intervals":%s,"truth":%s}', calibration, intervals, ...
        nirs4all.internal.toJSON(struct('sample_ids', {ids}, 'values', {num2cell(num2cell(input.y(:)), 2)}))));
    [~, metrics] = measure(ids); refused = '';
    try, measure(flipud(ids)); catch err, assert(~isempty(strfind(err.message, 'identities')), err.message); refused = 'identities'; end
    assert(~isempty(refused)); result = [result ',"metrics":' metrics ',"refused":"identities"'];
end
save([result '}']);
