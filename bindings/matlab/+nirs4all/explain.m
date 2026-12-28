function explained = explain(model, data, varargin)
%EXPLAIN How much each column moves the predictions.
%   The columns are those of DATA, the rows to explain as in nirs4all.predict: the explanation goes through
%   every step of the recipe. Nothing is fitted, and no target is read.
%   The method is 'auto', 'linear' (affine steps), 'permutation', 'kernel', 'exact', 'lime' or 'occlusion'.
%   Options include n_background (background rows), background_indices and sample_indices (from 0),
%   feature_names, group_width, group_ranges, baseline, random_state, output, engine, n_permutations,
%   n_coalitions, lime_kernel_width, lime_ridge, include_rows and sample_ids.
%   EXPLAINED has attributions, base_values, and the method and the rows that Core used.
model = nirs4all.internal.asModel(model);
if ~strcmp(model.kind, 'run'), error('nirs4all:Argument', 'Only the model of a run has an explanation'); end
o = nirs4all.internal.options(struct('method', 'auto', 'n_background', 100, 'background_indices', [], 'sample_indices', [], ...
    'output', [], 'feature_names', [], 'group_width', [], 'group_ranges', [], 'baseline', 'background', 'n_permutations', [], ...
    'n_coalitions', [], 'lime_kernel_width', [], 'lime_ridge', [], 'random_state', [], 'engine', 'n4m', 'include_rows', false, 'sample_ids', []), varargin);
if ~isempty(o.sample_ids), data = struct('X', data, 'sample_ids', {o.sample_ids}); end
o = rmfield(o, 'sample_ids'); pairs = {};
for name = fieldnames(o).'
    value = o.(name{1}); if isempty(value), continue; end
    if any(strcmp(name{1}, {'sample_indices', 'background_indices', 'feature_names'})), value = nirs4all.internal.list(value);
    elseif strcmp(name{1}, 'group_ranges') && isnumeric(value), value = nirs4all.internal.matrixJSON(value);
    else, value = nirs4all.internal.toJSON(value); end
    pairs = [pairs {name{1}, value}]; %#ok<AGROW>
end
rows = nirs4all.internal.newRows(data);
explained = nirs4all.internal.warn(nirs4all.internal.call('explain', nirs4all.internal.ask('explain'), nirs4all.internal.object('model', model.native_json, rows{:}, 'options', nirs4all.internal.object(pairs{:}))));
end
