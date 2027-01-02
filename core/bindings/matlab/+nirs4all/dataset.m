function data = dataset(X, y, varargin)
%DATASET Name the rows, the target and the metadata of some spectra, or read them from files.
%   You rarely need this function: nirs4all.run and nirs4all.predict read a path, or struct('X', X, 'y', y)
%   with the options below. IO has the rules on names, targets, groups, partitions and folds.
%   X is a matrix with one row for each sample (NaN is a missing value) or a struct of matrices for several
%   sources. Or X names files: the path of a table, of a file of an instrument, of a folder or of a
%   configuration in YAML or JSON; a cell array of paths; or a configuration, as
%   struct('train_x', 'X.csv', 'train_y', 'y.csv'). Matrices, tables and structs of columns can take the
%   place of these files. Or X is a dataset in its written form, nirs4all.dataset.v4: the JSON text that the property
%   record of a dataset gives, or a struct where a list of one item is a cell.
%   Y has numbers (NaN when not measured), or classes as text or logical values ('' when missing), with one
%   column for each target; or a struct with one field for each target.
%
%   Read a dataset with nirs4all.rows(data, struct('partition', 'train', 'site', 'A')).
%   Conditions must all hold. Use a cell for alternatives or '1..3' for a closed numeric range.
%   Positions start at one. Use the same conditions with x, y, metadata and metadata_numeric.
%   Use nirs4all.x_rows(data, {'s1', 's0'}) to read spectra in the given order.
%   Also see nirs4all.dataset_summary, bands, signal_type and get_tag.
%   Changes return the new dataset, for example data = nirs4all.declare(data, struct('repetition', 'plant')).
%   See nirs4all.add_samples, augment_samples, add_targets, add_metadata, add_metadata_column,
%   update_metadata, set_tag, remove_tag and set_folds. Pass the result to nirs4all.run or nirs4all.predict.
%
%   Options, which replace what the files say:
%     target        for one table: the column of the target
%     sample_ids     the names of the rows. By default the metadata column sample_id, or s0, s1...
%     metadata      a struct with one field for each column: numbers, or cells of text
%     groups        the group of each row, which the folds keep together, or the name of a metadata column
%     repetition    the metadata column that names the sample of each row, when a sample has several scans
%     independent_unit_ids  the metadata column of a unit larger than the sample, as the plot: the rows of one
%                   unit count once in the scores
%     partition     'train' (by default), 'val' or 'test', for all rows or a cell with one for each; or a
%                   struct with the numbers of the rows of each partition, as struct('train', 1:20, 'test', 21:30)
%     wavelengths   the position of each column; unit, 'nm' or 'cm-1', is theirs or that of the names of the
%                   columns. By default the unit that the names write, and 'nm' for wavelengths. Names that
%                   are bare numbers have no unit
%     feature_names  the names of the columns, in place of wavelengths; target_names those of the targets
%     task_type      'regression' or 'classification', when the type of y does not say it
%     folds         your folds: structs with fold_id, train_sample_ids and validation_sample_ids. With a repeated
%                   cross-validation, metadata is struct('repetition', n), the number of the repetition from 0
%     aggregate     the name of a column, or struct('column', name, 'method', method): also score the joined
%                   predictions of the rows with the same value in this column. Without repetition, the folds
%                   keep these rows together too
%     operands      other inputs of the steps, by name, as the recipe language describes them
%     name          the name of the dataset in the results. By default that of the file
if nargin == 1 && isstruct(X) && isscalar(X) && isfield(X, 'X')
    data = nirs4all.internal.asDataset(X); return
end
held = isa(X, 'nirs4all.internal.Dataset');
if held && nargin == 1, data = X; return; end
if nargin < 2, y = []; end
o = nirs4all.internal.options(struct('sample_ids', {{}}, 'metadata', [], 'groups', [], 'repetition', '', 'independent_unit_ids', '', 'partition', '', ...
    'wavelengths', [], 'unit', '', 'feature_names', {{}}, 'target_names', {{}}, 'task_type', '', 'folds', [], ...
    'aggregate', [], 'operands', [], 'target', '', 'name', ''), varargin);
text = known(X); some = @nirs4all.internal.optional; quoted = @jsonencode; operands = some(o.operands);
if (held || ~isempty(text)) && ~all(cellfun(@isempty, {y, o.sample_ids, o.metadata, o.groups, o.independent_unit_ids, o.partition, o.target, o.wavelengths, o.unit, o.feature_names, o.target_names}))
    error('nirs4all:Argument', 'This dataset already holds its target, its names, its partitions and its metadata');
end
if held, data = changed(X, o, operands, varargin(1:2:end)); return; end
input = text; frame = struct(); sources = {}; count = 0;
if isempty(text), [input, frame] = files(X); end
if isempty(input)
    [sources, matrices] = nirs4all.internal.datasetSources(X); count = size(matrices{1}, 1); if isempty(o.name), o.name = 'dataset'; end
    for k = 1:numel(sources), sources{k} = nirs4all.internal.object(sources{k}{:}, 'values', sprintf('{"array":%d}', k - 1)); end
end

% What the user says of each row goes in columns, and the rest in JSON.
[target_names, targets] = nirs4all.internal.datasetTargets(y, count, o.target_names); [lists, others] = nirs4all.internal.columnsOf(targets); mixed = ''; order = '';
if ~isempty(others)
    texts = cellfun(@nirs4all.internal.list, targets(2:2:end), 'UniformOutput', false); mixed = ['[' strjoin(texts, ',') ']']; lists = {};
end
if ~isempty(o.metadata)
    [names, values] = nirs4all.internal.named(o.metadata, 'metadata'); [own, others] = nirs4all.internal.columnsOf(nirs4all.internal.prefixed('metadata', names, values));
    lists = [lists own];
    if ~isempty(others)
        % null keeps the place of a column of the frame.
        texts = repmat({'null'}, size(names)); [~, at] = ismember(others(1:2:end), cellfun(@(name) ['metadata.' name], names, 'UniformOutput', false));
        texts(at) = others(2:2:end); pairs = [names; texts]; order = nirs4all.internal.object(pairs{:});
    end
end
if ~isempty(o.sample_ids), [~, ids] = nirs4all.internal.nameList(o.sample_ids, 'sample_ids'); lists = [lists nirs4all.internal.columnsOf({'row.name', ids})]; end
groups = ''; parts = '';
if nirs4all.internal.isPath(o.groups), groups = jsonencode(o.groups); elseif ~isempty(o.groups), lists = [lists nirs4all.internal.columnsOf({'row.group', o.groups})]; end
if nirs4all.internal.isPath(o.partition), parts = jsonencode(o.partition); elseif isstruct(o.partition), parts = partitions(o.partition);
elseif ~isempty(o.partition), lists = [lists nirs4all.internal.columnsOf({'row.partition', o.partition})]; end
single_ = ''; if isa(y, 'single'), single_ = '"float32"'; end
rows = nirs4all.internal.object('name', some(o.name, quoted), 'wavelengths', some(o.wavelengths, @nirs4all.internal.list), 'feature_names', some(o.feature_names, @nirs4all.internal.list), ...
    'unit', some(o.unit, quoted), 'targets', mixed, 'target_dtype', single_, 'target_names', target_names, 'task_type', some(o.task_type, quoted), 'metadata', order, 'groups', groups, ...
    'repetition', some(o.repetition, quoted), 'independent_unit_ids', some(o.independent_unit_ids, quoted), 'partitions', parts, ...
    'folds', nirs4all.internal.datasetFolds(o.folds), 'aggregate', some(o.aggregate));
frame.columns = lists; kept = nirs4all.internal.Folder();
if isempty(input)
    frame.record = nirs4all.internal.object('rows', rows, 'sources', ['[' strjoin(sources, ',') ']']); arrays = [repmat({'X'}, 1, numel(matrices)); matrices]; frame.arrays = arrays(:).';
    nirs4all.internal.writeFrame(kept.at('data'), frame); data = nirs4all.internal.Dataset(operands, kept, matrices); data.check(); return
end
flags = struct('output_data', kept.at('data')); request = nirs4all.internal.object('input', input, 'target', some(o.target, quoted), 'rows', rows, 'operands', operands, 'editable', 'true');
if ~isempty(lists) || isfield(frame, 'record'), given = nirs4all.internal.Folder(); nirs4all.internal.writeFrame(given.at('data'), frame); flags.data = {given}; end
nirs4all.internal.warn(nirs4all.internal.call('dataset', flags, request)); data = nirs4all.internal.Dataset(operands, kept, {});
end

% The options that a dataset can still take. GIVEN has the names of those that the user wrote.
function data = changed(data, o, operands, given)
if any(strcmp(given, 'operands')), data = data.with_operands(operands); end
if any(strcmp(given, 'folds')), data = nirs4all.set_folds(data, o.folds); end
fields = struct();
for key = {'name', 'task_type', 'aggregate', 'repetition'}
    if any(strcmp(given, key{1})), fields.(key{1}) = o.(key{1}); end
end
if ~isempty(fieldnames(fields)), data = nirs4all.declare(data, fields); end
data.check();
end

% The JSON of a written dataset, or '' for matrices and files.
function text = known(X)
text = '';
if isstring(X) && isscalar(X), X = char(X); end
if isstruct(X) && isscalar(X) && isfield(X, 'schema') && isfield(X, 'dataset')
    X.dataset.sources = nirs4all.internal.cells(X.dataset.sources); text = nirs4all.internal.toJSON(X, true);
elseif ischar(X) && ~isempty(regexp(X, '^\s*\{.*"nirs4all\.dataset\.v\d+"', 'once'))
    text = X;
end
end

% What IO reads: one path or several, or a configuration, whose matrices and tables go in FRAME. '' for matrices.
function [text, frame] = files(X)
text = ''; frame = struct();
if isstring(X), X = cellstr(X); if isscalar(X), X = X{1}; end, end
if ischar(X)
    text = X; if nirs4all.internal.isPath(X), text = jsonencode(X); end
elseif iscell(X)
    text = nirs4all.internal.list(X);
elseif isstruct(X) && isscalar(X)
    if all(structfun(@(v) isnumeric(v) || isa(v, 'table'), X)) && ~any(cellfun(@(name) isTable(name), fieldnames(X))), return; end
    input = X; labels = {}; frame.arrays = {}; frame.tables = {};
    for key = fieldnames(X).'
        name = key{1}; value = X.(name);
        if ~isTable(name) || ischar(value) || isstring(value) || iscell(value) || isstruct(value) && any(isfield(value, {'input', 'path', 'file'})), continue; end
        [values, columns] = nirs4all.internal.tableColumns(value);
        if isempty(columns) && isrow(values) && ~endsWith(name, '_x')
            spectra = [strtok(name, '_') '_x'];
            if ~isfield(input, spectra) || size(input.(spectra), 1) ~= 1, values = values(:); end
        end
        X.(name) = ['<' name '>']; named = ~isempty(columns); if ~named, columns = '[]'; end
        labels = [labels {X.(name), nirs4all.internal.object('columns', columns, 'named', jsonencode(named))}]; %#ok<AGROW>
        if isfloat(values) && ~isempty(regexp(name, '_[xy]$', 'once')), frame.arrays = [frame.arrays {X.(name), full(double(values))}]; continue; end
        titles = arrayfun(@(k) sprintf('%d', k), 0:size(values, 2) - 1, 'UniformOutput', false); if named, titles = nirs4all.internal.cells(jsondecode(columns)); end
        own = {};
        for k = 1:numel(titles)
            one = nirs4all.internal.column('table', values(:, k));
            if ischar(one), one = nirs4all.internal.column('table', cellfun(@plain, values(:, k), 'UniformOutput', false)); end
            own = [own {titles{k}, one}]; %#ok<AGROW>
        end
        frame.tables = [frame.tables {X.(name), own}];
    end
    text = nirs4all.internal.toJSON(X); if ~isempty(labels), frame.record = nirs4all.internal.object('tables', nirs4all.internal.object(labels{:})); end
end
end

% Whether the field of a configuration names a table.
function answer = isTable(name)
answer = ~isempty(regexp(name, '^((train|val|test)_(x|y|groups?|m|(sample)?meta(data)?)|metadata)$', 'once'));
end

% A cell of a table as text.
function text = plain(cell_)
if ischar(cell_), text = cell_; elseif isempty(cell_) || isequaln(cell_, NaN), text = ''; else, text = nirs4all.internal.toJSON(cell_); end
end

% The rows of each partition, which IO counts from 0.
function text = partitions(value)
pairs = [fieldnames(value).'; cellfun(@(rows) nirs4all.internal.list(double(rows) - 1), struct2cell(value).', 'UniformOutput', false)];
text = nirs4all.internal.object(pairs{:});
end
