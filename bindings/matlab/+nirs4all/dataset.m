function data = dataset(X, y, varargin)
%DATASET Name the rows, the target and the metadata of some spectra.
%   You rarely need this function: nirs4all.run and nirs4all.predict read struct('X', X, 'y', y) with the
%   options below.
%   X is a matrix with one row for each sample (NaN is a missing value), a struct of matrices for several
%   sources, the path of a record of IO, or its JSON text. Y has numbers (NaN when not measured), or
%   classes as text or logical values ('' when missing), with one column for each target; or a struct with
%   one field for each target.
%
%   Options:
%     sampleIds     the names of the rows. By default the metadata column sample_id, or s0, s1...
%     metadata      a struct with one field for each column: numbers, or cells of text
%     groups        the group of each row, which the folds keep together, or the name of a metadata column
%     repetition    the metadata column that names the sample of each row, when a sample has several scans
%     partition     'train' (by default), 'val' or 'test', for all rows or a cell with one for each
%     wavelengths   the position of each column, and unit, 'nm' (by default) or 'cm-1'
%     featureNames  the names of the columns; targetNames those of the targets
%     taskType      'regression' or 'classification', when the type of y does not say it
%     folds         your folds: structs with fold_id, train_sample_ids and validation_sample_ids
%     aggregate     struct('column', name, 'method', method): also score the joined predictions of the rows
%                   with the same value in this column
%     operands      other inputs of the steps, by name, as the recipe language describes them
%     name          the name of the dataset in the results
if nargin < 2, y = []; end
o = nirs4all.internal.options(struct('sampleIds', {{}}, 'metadata', [], 'groups', [], 'repetition', '', 'partition', 'train', ...
    'wavelengths', [], 'unit', 'nm', 'featureNames', {{}}, 'targetNames', {{}}, 'taskType', '', 'folds', [], ...
    'aggregate', [], 'operands', [], 'name', 'dataset'), varargin);
text = known(X);
if isempty(text)
    text = nirs4all.internal.record(X, y, o);
elseif ~isempty(y) || ~isempty(o.sampleIds) || ~isempty(o.metadata) || ~isempty(o.groups)
    error('nirs4all:Argument', 'This dataset already holds its target, its names and its metadata');
end
data = struct('kind', 'dataset', 'record', text, 'folds', {o.folds}, 'operands', {o.operands}, ...
    'aggregate', {o.aggregate}, 'repetition', o.repetition);
end

% The text of a record, or '' for matrices.
function text = known(X)
text = '';
if isstring(X) && isscalar(X), X = char(X); end
if isstruct(X) && isscalar(X) && isfield(X, 'schema') && isfield(X, 'dataset')
    if isfield(X, 'native_json'), text = X.native_json; else, text = nirs4all.internal.toJSON(X, true); end
elseif ischar(X)
    text = X;
    if ~nirs4all.internal.isPath(X), return; end
    if exist(X, 'file') ~= 2, error('nirs4all:Argument', 'There is no dataset file %s', X); end
    text = fileread(X);
    if isempty(regexp(text, '"nirs4all\.dataset\.v\d+"', 'once'))
        error('nirs4all:Argument', '%s is no record of a dataset. Read its table, and give struct(''X'', X, ''y'', y)', X);
    end
end
end
