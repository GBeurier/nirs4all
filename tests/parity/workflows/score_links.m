args = argv();
addpath(getenv('NIRS4ALL_MATLAB'));
[~, receipt] = nirs4all.openWorkspaceExperiment(args{1}, args{2}, 'expectedRevision', str2double(args{3}));
fprintf('%s', receipt);
