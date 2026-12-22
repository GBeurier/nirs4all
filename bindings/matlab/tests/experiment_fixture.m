function [experiment, workflow, X, sampleIds] = experiment_fixture(directory)
% Write a native experiment from the public dense record; also return its model
% and an identified query.
text = fileread(fullfile(fileparts(mfilename('fullpath')), 'fixtures', 'workflow_dense.json'));
workflow = nirs4all.run(text, 'archive', fullfile(directory, 'experiment-model.n4a'));
experiment = fullfile(directory, 'experiment');
nirs4all.saveExperiment([workflow.archive '.results'], experiment, workflow.archive);
record = nirs4all.fromNativeJSON(text);
X = record.dataset.sources(1).array.values([4 1 9], :);
sampleIds = {'query:4'; 'query:1'; 'query:9'};
end
