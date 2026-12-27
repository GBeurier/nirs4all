function found = prediction(answer)
%PREDICTION The predictions of an answer of Core.
block = first(answer.outputs); block = first(block.predictions);
found = struct('y_pred', [], 'sample_ids', {nirs4all.internal.cells(block.sample_ids).'}, 'target_names', {nirs4all.internal.cells(block.target_names)}, ...
    'y_proba', [], 'class_names', []);
found.y_pred = shaped(block.values, numel(found.sample_ids));
if isfield(answer, 'labels') && ~isempty(answer.labels)
    labels = answer.labels; if iscell(labels) && all(cellfun(@iscell, labels(:))), labels = cellfun(@(row) row(:).', labels(:), 'UniformOutput', false); labels = vertcat(labels{:}); end
    found.y_pred = shaped(labels, numel(found.sample_ids));
end
if isfield(answer, 'classification_probabilities') && ~isempty(answer.classification_probabilities)
    scores = first(answer.classification_probabilities);
    found.y_proba = shaped(scores.values, numel(found.sample_ids)); found.class_names = answer.class_labels;
    if ~isnumeric(found.class_names), found.class_names = nirs4all.internal.cells(found.class_names); end
end
if isfield(answer, 'native_json'), found.native_json = answer.native_json; found.row_identity = nirs4all.internal.member(answer.native_json, 'row_identity'); end
end

function item = first(items)
if iscell(items), item = items{1}; else, item = items(1); end
end

% One row for each sample, also for one sample.
function values = shaped(values, rows)
values = reshape(values, rows, []);
end
