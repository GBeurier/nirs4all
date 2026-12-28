function experiment = open_experiment(path)
%OPEN_EXPERIMENT Read a folder of nirs4all.save_experiment: nirs4all.results reads its scores, and model is its .n4a file.
path = nirs4all.internal.fullPath(path); experiment = nirs4all.internal.call('open_experiment', struct('input', path));
experiment.kind = 'experiment'; experiment.path = path; experiment.model = fullfile(path, 'model.n4a');
if exist(experiment.model, 'file') ~= 2, experiment.model = ''; end
end
