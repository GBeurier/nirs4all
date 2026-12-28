function data = dataset(X, y, varargin)
%DATASET Name the rows, the target and the metadata of some spectra, or read them from files.
%   You rarely need this function: nirs4all.run and nirs4all.predict read a path, or struct('X', X, 'y', y)
%   with the options below. IO has the rules on names, targets, groups, partitions and folds.
%   X is a matrix with one row for each sample (NaN is a missing value) or a struct of matrices for several
%   sources. Or X names files: the path of a table, of a file of an instrument, of a folder or of a
%   configuration in YAML or JSON; a cell array of paths; or a configuration, as
%   struct('train_x', 'X.csv', 'train_y', 'y.csv'). Or X is the record of IO, as a struct or as JSON text.
%   Y has numbers (NaN when not measured), or classes as text or logical values ('' when missing), with one
%   column for each target; or a struct with one field for each target.
%
%   Read an array or file dataset with nirs4all.rows(data, 'partition', 'train', 'site', 'A').
%   Conditions must all hold. Use a cell for alternatives or '1..3' for a closed numeric range.
%   Positions start at one. Use the same conditions with x, y, metadata and metadataNumeric.
%   Use nirs4all.xRows(data, {'s1', 's0'}) to read spectra in the given order.
%   Also see nirs4all.datasetSummary, bands, signalType and getTag.
%   Changes return the new dataset, for example data = nirs4all.declare(data, 'repetition', 'plant').
%   See nirs4all.addSamples, augmentSamples, addTargets, addMetadata, addMetadataColumn,
%   updateMetadata, setTag and setFolds. Pass the result to nirs4all.run or nirs4all.predict.
%
%   Options, which replace what the files say:
%     target        for one table: the column of the target
%     sampleIds     the names of the rows. By default the metadata column sample_id, or s0, s1...
%     metadata      a struct with one field for each column: numbers, or cells of text
%     groups        the group of each row, which the folds keep together, or the name of a metadata column
%     repetition    the metadata column that names the sample of each row, when a sample has several scans
%     independentUnitIds  the metadata column of a unit larger than the sample, as the plot: the rows of one
%                   unit count once in the scores
%     partition     'train' (by default), 'val' or 'test', for all rows or a cell with one for each; or a
%                   struct with the numbers of the rows of each partition, as struct('train', 1:20, 'test', 21:30)
%     wavelengths   the position of each column, and unit, 'nm' (by default) or 'cm-1'
%     featureNames  the names of the columns, in place of wavelengths; targetNames those of the targets
%     taskType      'regression' or 'classification', when the type of y does not say it
%     folds         your folds: structs with fold_id, train_sample_ids and validation_sample_ids
%     aggregate     the name of a column, or struct('column', name, 'method', method): also score the joined
%                   predictions of the rows with the same value in this column. Without repetition, the folds
%                   keep these rows together too
%     operands      other inputs of the steps, by name, as the recipe language describes them
%     name          the name of the dataset in the results. By default that of the file
held = isstruct(X) && isscalar(X) && isfield(X, 'kind') && strcmp(X.kind, 'dataset');
if held && nargin == 1, data = X; return; end
if nargin < 2, y = []; end
o = nirs4all.internal.options(struct('sampleIds', {{}}, 'metadata', [], 'groups', [], 'repetition', '', 'independentUnitIds', '', 'partition', '', ...
    'wavelengths', [], 'unit', 'nm', 'featureNames', {{}}, 'targetNames', {{}}, 'taskType', '', 'folds', [], ...
    'aggregate', [], 'operands', [], 'target', '', 'name', ''), varargin);
text = known(X); some = @nirs4all.internal.optional; quoted = @jsonencode;
beside = struct('folds', nirs4all.internal.datasetFolds(o.folds), 'operands', some(o.operands), 'aggregate', some(o.aggregate), 'repetition', some(o.repetition, quoted), 'row_numbers', '');
if held || ~isempty(text)
    if ~all(cellfun(@isempty, {y, o.sampleIds, o.metadata, o.groups, o.independentUnitIds, o.partition, o.target}))
        error('nirs4all:Argument', 'This dataset already holds its target, its names, its partitions and its metadata');
    end
    if ~held, data = struct('kind', 'dataset', 'record', text, 'beside', beside); return; end
    data = X; given = varargin(1:2:end);
    if ~isfield(data, 'view')
        for key = given
            if isfield(beside, key{1}), data.beside.(key{1}) = beside.(key{1}); end
        end
        return
    end
    if any(strcmp(given, 'operands')), data.inputs = beside.operands; end
    if any(strcmp(given, 'folds')), data = nirs4all.setFolds(data, o.folds); end
    fields = struct();
    for key = {'name', 'taskType', 'aggregate', 'repetition'}
        if any(strcmp(given, key{1})), fields.(key{1}) = o.(key{1}); end
    end
    changed = nirs4all.internal.datasetEdit(data, 'declare', nirs4all.internal.snake(fields));
    data = nirs4all.internal.asDataset(changed);
    data.view = changed.view; return
end
input = files(X); sources = ''; matrices = {}; count = 0;
if isempty(input)
    [described, matrices] = nirs4all.internal.datasetSources(X, o);
    sources = nirs4all.internal.toJSON(described); count = size(matrices{1}, 1);
    if isempty(o.name), o.name = 'dataset'; end
end
[columns, names, task] = nirs4all.internal.datasetTargets(y, count, o);
single_ = ''; if isa(y, 'single'), single_ = '"float32"'; end
metadata = ''; if ~isempty(o.metadata), metadata = nirs4all.internal.metadataText(o.metadata); end
groups = ''; if ischar(o.groups) && size(o.groups, 1) == 1, groups = jsonencode(o.groups); elseif ~isempty(o.groups), groups = nirs4all.internal.list(o.groups); end
rows = nirs4all.internal.object('name', some(o.name, quoted), 'sources', sources, 'sample_ids', some(o.sampleIds, @(ids) nirs4all.internal.nameList(ids, 'sampleIds')), ...
    'targets', columns, 'target_dtype', single_, 'target_names', names, 'task_type', task, 'metadata', metadata, 'groups', groups, 'repetition', beside.repetition, ...
    'independent_unit_ids', some(o.independentUnitIds, quoted), 'partitions', some(o.partition, @partitions), 'folds', beside.folds, 'aggregate', beside.aggregate);
data = nirs4all.internal.readDataset(rows, matrices, beside, input, some(o.target, quoted));
end

% The text of a record, or '' for matrices and files.
function text = known(X)
text = '';
if isstring(X) && isscalar(X), X = char(X); end
if isstruct(X) && isscalar(X) && isfield(X, 'schema') && isfield(X, 'dataset')
    if isfield(X, 'native_json'), text = X.native_json; else, text = nirs4all.internal.toJSON(X, true); end
elseif ischar(X) && ~isempty(regexp(X, '^\s*\{.*"nirs4all\.dataset\.v\d+"', 'once'))
    text = X;
end
end

% What IO reads: one path or several, or a configuration. '' for matrices.
function text = files(X)
text = '';
if isstring(X), X = cellstr(X); if isscalar(X), X = X{1}; end, end
if ischar(X)
    text = X; if nirs4all.internal.isPath(X), text = jsonencode(X); end
elseif iscell(X)
    text = nirs4all.internal.list(X);
elseif isstruct(X) && isscalar(X) && ~all(structfun(@isnumeric, X))
    text = nirs4all.internal.toJSON(X);
end
end

% The partition of the rows, or the rows of each partition, which IO counts from 0.
function text = partitions(value)
if ~isstruct(value), text = nirs4all.internal.list(value); return; end
pairs = [fieldnames(value).'; cellfun(@(rows) nirs4all.internal.list(double(rows) - 1), struct2cell(value).', 'UniformOutput', false)];
text = nirs4all.internal.object(pairs{:});
end
