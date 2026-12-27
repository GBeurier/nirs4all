args = argv();
addpath(getenv('NIRS4ALL_MATLAB'));
if numel(args) == 2
    valid = nirs4all.openExperiment(args{1});
    assert(numel(valid.predictions) == 17);
    nirs4all.openExperiment(args{2});
    return;
end
[~, receipt] = nirs4all.workspace(args{1}, 'query', 'runId', args{2}, 'expectedRevision', str2double(args{3}), 'readOnly', true);
fprintf('%s', receipt);
