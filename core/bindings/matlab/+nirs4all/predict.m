function found = predict(model, data, varargin)
%PREDICT Predict new rows.
%   MODEL is the result of nirs4all.run, a session, or the path of a .n4a file. DATA is a matrix, a struct with
%   X and optional sample_ids and metadata, or a dataset as in nirs4all.run. Several sources need a dataset.
%   Names of columns (feature_names) are matched to those of the training, in any order; without them the
%   columns are read by position. The option sample_ids names the rows of a matrix.
%   FOUND has raw_values for the numbers and y_pred for the values or class labels,
%   with one column for each target, sample_ids, target_names, and for classes that have
%   them the probabilities y_proba, with one column for each of class_names.
%   For a portable neural archive give profile 'onnx-neural-regression@1', X, sample_ids,
%   feature_names in physical order and input_representation. Set ORT_DYLIB_PATH and use
%   a Core program built with the onnx-runtime feature.
o = nirs4all.internal.options(struct('sample_ids', {{}}), varargin);
if isstruct(data) && isscalar(data) && isfield(data, 'profile') && (ischar(data.profile) || isstring(data.profile)) && startsWith(data.profile, 'onnx-neural-regression@')
    if ~strcmp(data.profile, 'onnx-neural-regression@1'), error('nirs4all:Argument', 'Unsupported neural prediction profile'); end
    if ~isempty(o.sample_ids)
        if isfield(data, 'sample_ids'), error('nirs4all:Argument', 'Give sample_ids only once'); end
        data.sample_ids = o.sample_ids;
    end
    fields = {'profile'; 'X'; 'sample_ids'; 'feature_names'; 'input_representation'};
    if ~isequal(sort(fieldnames(data)), sort(fields))
        error('nirs4all:Argument', 'Give X, feature_names, input_representation and sample_ids');
    end
    X = nirs4all.internal.matrix(data.X, 'X');
    record = nirs4all.internal.object('archive', nirs4all.internal.pathJSON(model), ...
        'values', nirs4all.internal.matrixJSON(X), ...
        'feature_names', nirs4all.internal.nameList(data.feature_names, 'feature_names', size(X, 2)), ...
        'sample_ids', nirs4all.internal.nameList(data.sample_ids, 'sample_ids', size(X, 1)), ...
        'input_representation', jsonencode(data.input_representation));
    found = nirs4all.command('onnx-neural-predict', struct(), record);
    found.sample_ids = nirs4all.internal.cells(found.sample_ids).';
    found.target_names = nirs4all.internal.cells(found.target_names);
    found.y_pred = reshape(found.values, numel(found.sample_ids), []);
    found.raw_values = found.y_pred;
    found.y_proba = [];
    found.class_names = [];
    found = rmfield(found, 'values');
    return
end
model = nirs4all.internal.asModel(model);
rows = nirs4all.internal.newRows(data, o.sample_ids); flags = nirs4all.internal.ask('predict');
if ~isempty(model.archive), [flags.archive, cleanup] = nirs4all.internal.temporary(model.archive); end %#ok<ASGLU>
answer = nirs4all.internal.call('predict', flags, nirs4all.internal.object('model', model.native_json, rows{:}));
found = nirs4all.internal.prediction(nirs4all.internal.warn(answer));
end
