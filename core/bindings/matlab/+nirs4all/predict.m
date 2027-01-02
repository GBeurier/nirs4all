function found = predict(model, data, varargin)
%PREDICT Predict new rows.
%   MODEL is the result of nirs4all.run, one of its models, a session, the path of a .n4a or .onnx file, or the
%   uint8 bytes of a .n4a file. DATA is a matrix, a struct with X and optional sample_ids and metadata, or a dataset
%   as in nirs4all.run. Several sources need a dataset. Names of columns (feature_names) are matched to those of the
%   training, in any order; without them the columns are read by position. The option sample_ids names the rows of a
%   matrix. The option predictor is 'refit', 'average', 'weighted_average' or the name of a fold: all but the first
%   need a run with keep_models, 'all'.
%   FOUND has sample_ids, predicted with one column for each target, and for classes that have them the
%   probabilities, with one column for each of classes. DATA with targets gives the scores too.
%   For a portable neural archive give profile 'onnx-neural-regression@1', X, sample_ids,
%   feature_names in physical order and input_representation. This and .onnx files need ORT_DYLIB_PATH and
%   a Core program built with the onnx-runtime feature.
%
%   Example:
%     found = nirs4all.predict(result, struct('X', X, 'y', y));
%     found.predicted
%     found.score('rmse')
o = nirs4all.internal.given({'sample_ids', 'predictor'}, varargin); ids = {}; predictor = '';
if isfield(o, 'sample_ids'), ids = o.sample_ids; end
if isfield(o, 'predictor'), predictor = jsonencode(o.predictor); end
if isstruct(data) && isscalar(data) && isfield(data, 'profile') && (ischar(data.profile) || isstring(data.profile)) && startsWith(data.profile, 'onnx-neural-regression@')
    if ~strcmp(data.profile, 'onnx-neural-regression@1'), error('nirs4all:Argument', 'Unsupported neural prediction profile'); end
    if ~isempty(ids)
        if isfield(data, 'sample_ids'), error('nirs4all:Argument', 'Give sample_ids only once'); end
        data.sample_ids = ids;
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
    answer = nirs4all.command('onnx-neural-predict', struct(), record); ids = nirs4all.internal.cells(answer.sample_ids);
    found = nirs4all.predictions(reshape(answer.values, numel(ids), []), 'sample_ids', ids, 'targets', nirs4all.internal.cells(answer.target_names));
    return
end
[flags, kept] = nirs4all.internal.modelFlags(model, 'predict'); [rows, flags] = nirs4all.internal.newRows(data, ids, flags); %#ok<ASGLU>
results = nirs4all.internal.made('predict', nirs4all.internal.object(rows{:}, 'predictor', predictor), flags);
nirs4all.internal.warn(struct('warnings', {results.warnings}));
found = nirs4all.internal.Predictions(results);
end
