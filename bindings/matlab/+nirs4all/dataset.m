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
if nargin < 2, y = []; end
o = nirs4all.internal.options(struct('sampleIds', {{}}, 'metadata', [], 'groups', [], 'repetition', '', 'independentUnitIds', '', 'partition', '', ...
    'wavelengths', [], 'unit', 'nm', 'featureNames', {{}}, 'targetNames', {{}}, 'taskType', '', 'folds', [], ...
    'aggregate', [], 'operands', [], 'target', '', 'name', ''), varargin);
text = known(X); some = @nirs4all.internal.optional; quoted = @jsonencode;
beside = struct('folds', folds(o.folds), 'operands', some(o.operands), 'aggregate', some(o.aggregate), 'repetition', some(o.repetition, quoted), 'row_numbers', '');
if ~isempty(text)
    if ~all(cellfun(@isempty, {y, o.sampleIds, o.metadata, o.groups, o.independentUnitIds, o.partition, o.target}))
        error('nirs4all:Argument', 'This dataset already holds its target, its names, its partitions and its metadata');
    end
    data = struct('kind', 'dataset', 'record', text, 'beside', beside); return
end
input = files(X); sources = ''; matrices = ''; count = 0; limit = {};
if isempty(input)
    [sources, matrices, count] = sourcesOf(X, o); limit = {count}; if isempty(o.name), o.name = 'dataset'; end
end
[columns, names, task] = targets(y, count, o);
single_ = ''; if isa(y, 'single'), single_ = '"float32"'; end
metadata = ''; if ~isempty(o.metadata), metadata = nirs4all.internal.metadataText(o.metadata); end
groups = ''; if ischar(o.groups) && size(o.groups, 1) == 1, groups = jsonencode(o.groups); elseif ~isempty(o.groups), groups = nirs4all.internal.list(o.groups); end
rows = nirs4all.internal.object('name', some(o.name, quoted), 'sources', sources, 'sample_ids', some(o.sampleIds, @(ids) nirs4all.internal.nameList(ids, 'sampleIds', limit{:})), ...
    'targets', columns, 'target_dtype', single_, 'target_names', names, 'task_type', task, 'metadata', metadata, 'groups', groups, 'repetition', beside.repetition, ...
    'independent_unit_ids', some(o.independentUnitIds, quoted), 'partitions', some(o.partition, @partitions), 'folds', beside.folds, 'aggregate', beside.aggregate);
[place, cleanup] = nirs4all.internal.temporary(); %#ok<ASGLU>
[answer, text] = nirs4all.internal.call('dataset-read', struct('record', place), nirs4all.internal.object('input', input, 'target', some(o.target, quoted), ...
    'rows', rows, 'matrices', matrices, 'operands', beside.operands));
nirs4all.internal.warn(answer);
for name = fieldnames(beside).', beside.(name{1}) = nirs4all.internal.member(text, name{1}); end
data = struct('kind', 'dataset', 'record', fileread(place), 'beside', beside);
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

% The matrices, and what the user says of their columns.
function [described, matrices, count] = sourcesOf(X, o)
if isa(X, 'containers.Map'), names = X.keys(); sources = X.values();
elseif isstruct(X) && isscalar(X), names = fieldnames(X).'; sources = struct2cell(X).';
else, names = {'spectra'}; sources = {X}; end
if ~isempty(o.wavelengths) && ~isempty(o.featureNames), error('nirs4all:Argument', 'wavelengths and featureNames both describe the columns: give one of them'); end
if numel(sources) > 1 && ~(isempty(o.wavelengths) && isempty(o.featureNames)), error('nirs4all:Argument', 'wavelengths and featureNames describe one source'); end
headers = ''; unit = '';
if ~isempty(o.wavelengths), headers = nirs4all.internal.list(double(o.wavelengths)); unit = jsonencode(o.unit); end
if ~isempty(o.featureNames), headers = nirs4all.internal.nameList(o.featureNames, 'featureNames'); end
matrices = cellfun(@(source) nirs4all.internal.matrixJSON(nirs4all.internal.matrix(source, 'X')), sources, 'UniformOutput', false); matrices = ['[' strjoin(matrices, ',') ']'];
described = cellfun(@(name) nirs4all.internal.object('name', jsonencode(name), 'headers', headers, 'unit', unit), names, 'UniformOutput', false); described = ['[' strjoin(described, ',') ']'];
count = size(sources{1}, 1);
end

% The cells of each target. Numbers are measured values; text and logical values are classes. A row is one
% target, or the targets of the one sample of X.
function [text, names, task] = targets(y, count, o)
text = ''; names = ''; task = nirs4all.internal.optional(o.taskType, @jsonencode);
if ~isempty(o.targetNames), names = nirs4all.internal.list(o.targetNames); end
if isempty(y), return; end
if isstruct(y) && isscalar(y)
    if isempty(names), names = nirs4all.internal.list(fieldnames(y)); end
    columns = struct2cell(y).';
else
    if ischar(y) || isstring(y), y = cellstr(y); end
    if isrow(y) && count ~= 1, y = y(:); end
    columns = arrayfun(@(k) y(:, k), 1:size(y, 2), 'UniformOutput', false);
end
if isempty(task) && any(cellfun(@(column) iscell(column) || ischar(column) || islogical(column), columns)), task = '"classification"'; end
columns = cellfun(@cells_, columns, 'UniformOutput', false); text = ['[' strjoin(columns, ',') ']'];
end

% A measured value has an exponent, so that no reader takes a large one for an exact integer.
function text = cells_(column)
if islogical(column), names = {'false', 'true'}; column = names(column + 1); end
if ~isfloat(column), text = nirs4all.internal.list(column); return; end
if ~isreal(column) || any(isinf(column(:))), error('nirs4all:Argument', 'y has an infinite value: write NaN for one that is not measured'); end
text = ['[' strrep(strjoin(arrayfun(@(value) sprintf('%.16e', value), column(:).', 'UniformOutput', false), ','), 'NaN', 'null') ']'];
end

% The partition of the rows, or the rows of each partition, which IO counts from 0.
function text = partitions(value)
if ~isstruct(value), text = nirs4all.internal.list(value); return; end
pairs = [fieldnames(value).'; cellfun(@(rows) nirs4all.internal.list(double(rows) - 1), struct2cell(value).', 'UniformOutput', false)];
text = nirs4all.internal.object(pairs{:});
end

% One name stays a list.
function text = folds(value)
texts = cellfun(@(fold) nirs4all.internal.object('fold_id', nirs4all.internal.optional(fold.fold_id, @jsonencode), 'train_sample_ids', nirs4all.internal.list(fold.train_sample_ids), ...
    'validation_sample_ids', nirs4all.internal.list(fold.validation_sample_ids)), nirs4all.internal.cells(value), 'UniformOutput', false);
text = ''; if ~isempty(texts), text = ['[' strjoin(texts, ',') ']']; end
end
