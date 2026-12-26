function text = predictedRows(yPred, sampleIds, yTrue, classes, o)
%PREDICTEDROWS Rows of predictions for a calibration. Repeated scans of a sample repeat its name.
if isrow(yPred) && numel(yPred) > 1 && numel(yPred) == rowsOf(sampleIds), yPred = yPred(:); end
n = size(yPred, 1); truth = '';
if ~isempty(yTrue)
    if ischar(yTrue), yTrue = cellstr(yTrue); end
    if isrow(yTrue) && numel(yTrue) == n, yTrue = yTrue(:); end
    if size(yTrue, 1) ~= n, error('nirs4all:Argument', 'yTrue has %d rows for %d', size(yTrue, 1), n); end
    if ~classes
        truth = nirs4all.internal.matrixJSON(finite(yTrue, 'yTrue'));
    elseif iscell(yTrue)
        rows = cellfun(@(value) nirs4all.internal.list({value}), yTrue(:, 1).', 'UniformOutput', false); truth = ['[' strjoin(rows, ',') ']'];
    else
        truth = nirs4all.internal.matrixJSON(yTrue(:, 1));
    end
end
groups = '';
if ~isempty(o.groups)
    [names, values] = nirs4all.internal.metadataColumns(o.groups, n); pairs = [names; cellfun(@nirs4all.internal.list, values, 'UniformOutput', false)]; groups = nirs4all.internal.object(pairs{:});
end
augmented = ''; if isfield(o, 'augmented') && ~isempty(o.augmented), augmented = nirs4all.internal.list(logical(o.augmented)); end
text = nirs4all.internal.object('sample_ids', nirs4all.internal.list(nirs4all.internal.sampleNames(sampleIds, n, 'sampleIds')), 'predictions', nirs4all.internal.matrixJSON(finite(yPred, 'yPred')), ...
    'unit_ids', named(o.unitIds, n, 'unitIds'), 'origin_ids', named(o.originIds, n, 'originIds'), ...
    'truth', truth, 'augmented', augmented, 'groups', groups);
end

function text = named(ids, n, what)
text = ''; if ~isempty(ids), text = nirs4all.internal.list(nirs4all.internal.sampleNames(ids, n, what)); end
end

function values = finite(values, what)
values = nirs4all.internal.matrix(values, what);
if any(isnan(values(:))), error('nirs4all:Argument', '%s has a missing value', what); end
end

function n = rowsOf(ids)
n = numel(ids); if ischar(ids), n = size(ids, 1); end
end
