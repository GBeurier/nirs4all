function found = predict(model, data, varargin)
%PREDICT Predict new rows.
%   MODEL is the result of nirs4all.run, a session, or the path of a .n4a file. DATA is a matrix, a struct with
%   X and optional sampleIds and metadata, or a dataset as in nirs4all.run. Several sources need a dataset.
%   Names of columns (featureNames) are matched to those of the training, in any order; without them the
%   columns are read by position. The option sampleIds names the rows of a matrix.
%   FOUND has y_pred, with one column for each target, sample_ids, target_names, and for classes that have
%   them the probabilities y_proba, with one column for each of class_names.
o = nirs4all.internal.options(struct('sampleIds', {{}}), varargin); model = nirs4all.internal.asModel(model);
if ~isempty(o.sampleIds)
    if ~isnumeric(data), error('nirs4all:Argument', 'sampleIds names the rows of a matrix: this dataset has its own'); end
    data = struct('X', data, 'sampleIds', {o.sampleIds});
end
if strcmp(model.kind, 'multimodal'), found = multimodal(model, data); return; end
rows = nirs4all.internal.newRows(data);
if strcmp(model.kind, 'fit')
    [path, cleanup] = nirs4all.internal.temporary(model.archive); %#ok<ASGLU>
    flags = nirs4all.internal.ask('predict'); flags.archive = path;
    answer = nirs4all.internal.call('model-predict', flags, nirs4all.internal.object(rows{:}));
else
    answer = nirs4all.internal.call('pipeline-predict', nirs4all.internal.ask('predict'), nirs4all.internal.object('model', model.native_json, rows{:}));
end
found = nirs4all.internal.prediction(nirs4all.internal.warn(answer));
end

% One model for each target.
function found = multimodal(model, data)
answer = nirs4all.internal.call('native-multimodal-predict', nirs4all.internal.ask('predict'), nirs4all.internal.object('model', model.native_json, 'dataset', nirs4all.internal.datasetText(data)));
results = nirs4all.internal.cells(answer.target_results); parts = cellfun(@(one) nirs4all.internal.prediction(one.replay), results);
found = parts(1); found.y_pred = [parts.y_pred]; found.native_json = answer.native_json;
found.target_names = cellfun(@(one) one.target_name, results, 'UniformOutput', false);
end
