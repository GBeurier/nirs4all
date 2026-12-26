function text = record(X, y, o)
%RECORD The record of IO, nirs4all.dataset.v1, of some matrices. IO checks it. O has the options of dataset().
[names, sources] = sourcesOf(X); n = size(sources{1}, 1);
if any(cellfun(@(source) size(source, 1), sources) ~= n), error('nirs4all:Argument', 'All sources must have the same rows'); end
[known, metadata] = nirs4all.internal.metadataColumns(o.metadata, n);
own = find(strcmp(known, 'sample_id'), 1);
if ~isempty(o.sampleIds)
    ids = nirs4all.internal.sampleNames(o.sampleIds, n, 'sampleIds');
    if numel(unique(ids)) ~= n, error('nirs4all:Argument', 'sampleIds must be different names'); end
elseif ~isempty(own) && allNamed(metadata{own}, n)
    ids = nirs4all.internal.words(metadata{own}); if isempty(o.repetition), known(own) = []; metadata(own) = []; end
else
    ids = arrayfun(@(i) sprintf('s%d', i), 0:n-1, 'UniformOutput', false);
end
origins = ids;
if ~isempty(o.repetition)
    origins = nirs4all.internal.words(column(known, metadata, o.repetition)); empty = cellfun(@isempty, origins);
    origins(empty) = strcat(ids(empty), {' without a name'});
end
groups = 'null';
if ~isempty(o.groups)
    if ischar(o.groups) && size(o.groups, 1) == 1 && n > 1, o.groups = column(known, metadata, o.groups); end
    groups = nirs4all.internal.words(o.groups);
    if numel(groups) ~= n || any(cellfun(@isempty, groups)), error('nirs4all:Argument', 'groups needs one group for each of the %d rows', n); end
    groups = array(textType(groups), n, nirs4all.internal.list(groups));
end
partition = cellstr(o.partition); if isscalar(partition), partition = repmat(partition, 1, n); end
if numel(partition) ~= n, error('nirs4all:Argument', 'partition needs one value, or one for each of the %d rows', n); end
if numel(sources) > 1 && ~(isempty(o.wavelengths) && isempty(o.featureNames))
    error('nirs4all:Argument', 'wavelengths and featureNames describe one source');
end
blocks = cellfun(@(name, source) block(name, source, nirs4all.internal.list(ids), o), names, sources, 'UniformOutput', false);
cells_ = [known; cellfun(@nirs4all.internal.list, metadata, 'UniformOutput', false)];
extra = ''; if ~isempty(known), extra = nirs4all.internal.object(cells_{:}); end
target = targets(y, n, o);
text = nirs4all.internal.object('schema', '"nirs4all.multimodal-dataset"', 'schema_version', '1', 'name', jsonencode(o.name), ...
    'sample_ids', nirs4all.internal.list(ids), 'sources', ['[' strjoin(blocks, ',') ']'], 'groups', groups, ...
    'partitions', array('<U7', n, nirs4all.internal.list(partition)), 'metadata', extra, target{:});
text = nirs4all.internal.object('schema', '"nirs4all.dataset.v1"', 'schema_version', '1', 'origin_ids', nirs4all.internal.list(origins), ...
    'fold_ids', nirs4all.internal.list(cell(1, n)), 'dataset', text);
end

function [names, sources] = sourcesOf(X)
if isa(X, 'containers.Map'), names = X.keys(); sources = X.values();
elseif isstruct(X) && isscalar(X), names = fieldnames(X).'; sources = struct2cell(X).';
else, names = {'spectra'}; sources = {X}; end
sources = cellfun(@(source) nirs4all.internal.matrix(source, 'X'), sources, 'UniformOutput', false);
end

function text = block(name, source, ids, o)
width = size(source, 2); features = 'null'; units = '{}'; places = '{}';
if ~isempty(o.featureNames), features = nirs4all.internal.list(nirs4all.internal.sampleNames(o.featureNames, width, 'featureNames')); end
if ~isempty(o.wavelengths)
    if numel(o.wavelengths) ~= width, error('nirs4all:Argument', 'wavelengths has %d positions for %d columns', numel(o.wavelengths), width); end
    units = nirs4all.internal.object('feature', jsonencode(o.unit)); places = nirs4all.internal.object('feature', nirs4all.internal.list(double(o.wavelengths)));
end
text = nirs4all.internal.object('name', jsonencode(name), 'sample_ids', ids, 'representation_id', '"tabular_numeric"', ...
    'axes', '["sample","feature"]', 'feature_names', features, 'axis_units', units, 'axis_coordinates', places, ...
    'array', array('float64', size(source), nirs4all.internal.matrixJSON(source)));
end

% Numbers are measured values; text and logical values are classes. `target_mask` says which are known.
function pairs = targets(y, n, o)
task = nirs4all.internal.optional(o.taskType, @jsonencode);
if isempty(y), pairs = {'y', 'null', 'target_names', '[]', 'task_type', task}; return; end
names = {};
if isstruct(y) && isscalar(y), names = fieldnames(y).'; y = struct2cell(y).'; y = cellfun(@(c) c(:), y, 'UniformOutput', false); y = [y{:}]; end
if ischar(y) || isstring(y), y = cellstr(y); end
if islogical(y), text = {'false', 'true'}; y = reshape(text(y + 1), size(y)); end
if isrow(y) && numel(y) == n, y = y(:); end
if size(y, 1) ~= n, error('nirs4all:Argument', 'y has %d values for %d rows', size(y, 1), n); end
classes = iscell(y); whole = ~classes && strcmp(o.taskType, 'classification');
if classes, known = ~cellfun(@isempty, y); type = textType(y); else
    if ~isnumeric(y) || any(isinf(y(:))), error('nirs4all:Argument', 'y has numbers, text or logical values, and NaN or '''' for a missing one'); end
    y = double(y); known = ~isnan(y); type = 'float64';
    if whole && any(y(known) ~= fix(y(known))), error('nirs4all:Argument', 'The classes in y must be whole numbers, or text'); end
end
if any(known(:)), y(~known) = y(find(known, 1)); elseif ~classes, y(:) = 0; end
if whole, type = 'int64'; end
if ~isempty(o.targetNames), names = cellstr(o.targetNames); end
if isempty(names)
    names = {'y'}; if size(y, 2) > 1, names = arrayfun(@(i) sprintf('y%d', i), 0:size(y, 2)-1, 'UniformOutput', false); end
end
if classes && isempty(task), task = '"classification"'; end
shape = size(y); if shape(2) == 1, shape = n; end
mask = ''; if ~all(known(:)), mask = array('bool', shape, table(num2cell(known), shape)); end
if ~classes, y = num2cell(y); end
pairs = {'y', array(type, shape, table(y, shape)), 'target_mask', mask, 'target_names', nirs4all.internal.list(names), 'task_type', task};
end

function text = table(values, shape)
if isscalar(shape), text = nirs4all.internal.list(values); return; end
rows = arrayfun(@(i) nirs4all.internal.list(values(i, :)), 1:shape(1), 'UniformOutput', false); text = ['[' strjoin(rows, ',') ']'];
end

function text = array(type, shape, values)
text = nirs4all.internal.object('dtype', jsonencode(type), 'shape', nirs4all.internal.list(shape), 'values', values);
end

function type = textType(values)
type = sprintf('<U%d', max([1 cellfun(@numel, values(:).')]));
end

function answer = allNamed(values, n)
values = nirs4all.internal.words(values);
answer = ~any(cellfun(@isempty, values)) && numel(unique(values)) == n;
end

function values = column(names, values, name)
found = strcmp(names, name);
if ~any(found), error('nirs4all:Argument', 'There is no metadata column %s', name); end
values = values{found};
end
