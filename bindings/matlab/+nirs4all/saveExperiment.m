function experiment = saveExperiment(object, destination, modelArchive)
%SAVEEXPERIMENT Write the scores, the predictions and the model of a run in a new folder.
%   OBJECT is the result of nirs4all.run, or a folder of results with MODELARCHIVE, its .n4a file.
if nargin < 3, modelArchive = ''; end
destination = nirs4all.internal.fullPath(destination);
if nirs4all.internal.isPath(object)
    nirs4all.internal.call('experiment-save', struct('input', nirs4all.internal.fullPath(object), 'destination', destination, 'archive', nirs4all.internal.fullPath(modelArchive)));
else
    model = nirs4all.internal.asModel(object); nirs4all.internal.call('pipeline-save', struct('destination', destination), model.native_json);
end
experiment = nirs4all.openExperiment(destination);
end
