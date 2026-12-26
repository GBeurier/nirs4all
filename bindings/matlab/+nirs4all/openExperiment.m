function experiment = openExperiment(path)
%OPENEXPERIMENT Read a folder of nirs4all.saveExperiment: nirs4all.results reads its scores, and model is its .n4a file.
path = nirs4all.internal.fullPath(path); experiment = nirs4all.internal.call('experiment-open', struct('input', path));
experiment.kind = 'experiment'; experiment.path = path; experiment.model = fullfile(path, 'model.n4a');
if exist(experiment.model, 'file') ~= 2, experiment.model = ''; end
end
