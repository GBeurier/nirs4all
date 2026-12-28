args = argv();
addpath(getenv('NIRS4ALL_MATLAB'));
if numel(args) == 2
    valid = nirs4all.open_experiment(args{1});
    assert(numel(valid.predictions) == 17);
    nirs4all.open_experiment(args{2});
    return;
end
[~, receipt] = nirs4all.workspace(args{1}, 'query', 'run_id', args{2}, 'expected_revision', str2double(args{3}), 'read_only', true);
fprintf('%s', receipt);
