function found = predict(model, data, varargin)
%PREDICT Predict new rows.
%   MODEL is the result of nirs4all.run, a session, or the path of a .n4a file. DATA is a matrix, a struct with
%   X and optional sampleIds and metadata, or a dataset as in nirs4all.run. Several sources need a dataset.
%   Names of columns (featureNames) are matched to those of the training, in any order; without them the
%   columns are read by position. The option sampleIds names the rows of a matrix.
%   FOUND has raw_values for the numbers and y_pred for the values or class labels,
%   with one column for each target, sample_ids, target_names, and for classes that have
%   them the probabilities y_proba, with one column for each of class_names.
o = nirs4all.internal.options(struct('sampleIds', {{}}), varargin); model = nirs4all.internal.asModel(model, false);
if ~isempty(o.sampleIds)
    if ~isnumeric(data), error('nirs4all:Argument', 'sampleIds names the rows of a matrix: this dataset has its own'); end
    data = struct('X', data, 'sampleIds', {o.sampleIds});
end
rows = nirs4all.internal.newRows(data); flags = nirs4all.internal.ask('predict');
if ~isempty(model.archive), [flags.archive, cleanup] = nirs4all.internal.temporary(model.archive); end %#ok<ASGLU>
answer = nirs4all.internal.call('model-predict', flags, nirs4all.internal.object('model', model.native_json, rows{:}));
found = nirs4all.internal.prediction(nirs4all.internal.warn(answer));
end
