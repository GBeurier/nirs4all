function explained = explain(model, data, varargin)
%EXPLAIN How much each column moves the predictions.
%   The columns are those of DATA, the rows to explain as in nirs4all.predict: the explanation goes through
%   every step of the recipe. Nothing is fitted, and no target is read.
%   The options are method ('auto', 'linear', which is exact when every step is affine, or 'permutation',
%   sampled for any model) and the other options of Core: nSamples (rows of the background), backgroundIndices
%   and sampleIndices (from 0), featureNames, groupRanges, baseline.
%   EXPLAINED has attributions, base_values, and the method and the rows that Core used.
model = nirs4all.internal.asModel(model);
if ~strcmp(model.kind, 'run'), error('nirs4all:Argument', 'Only the model of a run has an explanation'); end
o = nirs4all.internal.snake(varargin); pairs = {};
for name = fieldnames(o).'
    value = o.(name{1});
    if any(strcmp(name{1}, {'sample_indices', 'background_indices', 'feature_names'})), value = nirs4all.internal.list(value);
    elseif strcmp(name{1}, 'group_ranges') && isnumeric(value), value = nirs4all.internal.matrixJSON(value);
    else, value = nirs4all.internal.toJSON(value); end
    pairs = [pairs {name{1}, value}]; %#ok<AGROW>
end
rows = nirs4all.internal.newRows(data);
explained = nirs4all.internal.warn(nirs4all.internal.call('pipeline-explain', nirs4all.internal.ask('explain'), nirs4all.internal.object('model', model.native_json, rows{:}, 'options', nirs4all.internal.object(pairs{:}))));
end
