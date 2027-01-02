function text = predictedRows(y_pred, sample_ids, y_true, o)
%PREDICTEDROWS Rows of predictions for a calibration. Repeated scans of a sample repeat its name.
if isempty(sample_ids) && isfield(o, 'given_ids'), count = rowsOf(o.given_ids); else, count = rowsOf(sample_ids); end
[y_pred, predictions] = nirs4all.internal.tableColumns(y_pred);
if isfield(o, 'target_names'), predictions = nirs4all.internal.list(o.target_names); end
[y_true, measured] = nirs4all.internal.tableColumns(y_true);
if isrow(y_pred) && numel(y_pred) > 1 && numel(y_pred) == count, y_pred = y_pred(:); end
n = size(y_pred, 1); truth = '';
if ~isempty(y_true)
    if ischar(y_true) || isstring(y_true), y_true = cellstr(y_true); end
    if isrow(y_true) && numel(y_true) == n, y_true = y_true(:); end
    if size(y_true, 1) ~= n, error('nirs4all:Argument', 'y_true has %d rows for %d', size(y_true, 1), n); end
    if iscell(y_true)
        rows = arrayfun(@(i) nirs4all.internal.list(y_true(i, :)), 1:n, 'UniformOutput', false);
        truth = ['[' strjoin(rows, ',') ']'];
    else
        truth = nirs4all.internal.matrixJSON(finite(y_true, 'y_true'));
    end
end
groups = '';
if ~isempty(o.groups)
    [names, values] = nirs4all.internal.named(o.groups, 'groups'); pairs = [names; cellfun(@nirs4all.internal.list, values, 'UniformOutput', false)]; groups = nirs4all.internal.object(pairs{:});
end
augmented = ''; if isfield(o, 'augmented') && ~isempty(o.augmented), augmented = nirs4all.internal.list(logical(o.augmented)); end
identity = ''; if isfield(o, 'row_identity'), identity = o.row_identity; end
text = nirs4all.internal.object('sample_ids', nirs4all.internal.nameList(sample_ids, 'sample_ids'), 'predictions', nirs4all.internal.matrixJSON(finite(y_pred, 'y_pred')), ...
    'unit_ids', texts(o.unit_ids, 'unit_ids'), 'origin_ids', texts(o.origin_ids, 'origin_ids'), ...
    'prediction_names', predictions, 'truth_names', measured, 'truth', truth, 'augmented', augmented, 'groups', groups, 'row_identity', identity);
end

function text = texts(ids, what)
text = ''; if ~isempty(ids), text = nirs4all.internal.nameList(ids, what); end
end

function values = finite(values, what)
values = nirs4all.internal.matrix(values, what);
if any(isnan(values(:))), error('nirs4all:Argument', '%s has a missing value', what); end
end

function n = rowsOf(ids)
n = numel(ids); if ischar(ids), n = size(ids, 1); end
end
