args = argv();
addpath(getenv('NIRS4ALL_MATLAB'));
if numel(args) == 2
    valid = nirs4all.resultView(args{1});
    assert(numel(valid.predictions) == 17);
    nirs4all.resultView(args{2});
    return;
end
[~, receipt] = nirs4all.openWorkspaceExperiment(args{1}, args{2}, 'expectedRevision', str2double(args{3}));
fprintf('%s', receipt);
