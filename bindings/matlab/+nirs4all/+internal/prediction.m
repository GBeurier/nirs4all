function found = prediction(answer)
%PREDICTION The predictions of an answer of Core.
found = struct('sample_ids', {nirs4all.internal.cells(answer.sample_ids).'}, 'target_names', {nirs4all.internal.cells(answer.target_names)}, ...
    'y_proba', [], 'class_names', [], 'native_json', answer.native_json, 'row_identity', nirs4all.internal.member(answer.native_json, 'row_identity'));
found.unnamed_targets = isfield(answer, 'unnamed_targets') && answer.unnamed_targets;
rows = numel(found.sample_ids);
values = answer.y_pred;
if iscell(values) && all(cellfun(@iscell, values(:)))
    values = cellfun(@(row) row(:).', values(:), 'UniformOutput', false); values = vertcat(values{:});
end
found.y_pred = reshape(values, rows, []);
found.raw_values = reshape(answer.raw_values, rows, []);
if isfield(answer, 'class_names'), found.class_names = answer.class_names(:).'; end
if isfield(answer, 'y_proba')
    found.y_proba = answer.y_proba;
    if numel(found.target_names) == 1, found.y_proba = reshape(found.y_proba, rows, []); end
end
end
