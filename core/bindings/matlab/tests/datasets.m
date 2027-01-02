function datasets()
% A dataset on its way to Core: its numbers, names and cells go in a file, which every call uses again.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
place = tempname(); mkdir(place); cleanup = onCleanup(@() rmdir(place, 's'));
previous = warning('off', 'all'); restore = onCleanup(@() warning(previous));
blocks(place);
cells_of_a_user();
if isempty(getenv('NIRS4ALL_CORE_CLI')), disp('datasets: without the program of Core'); return; end
declared();
written();
files(place);
folds();
disp('datasets: the file of a dataset has every number, name and missing value, and is written once.');
end

function blocks(place)
% A matrix over 2^31 bytes goes in parts. Here a part has 2, 3 or all of the 21 numbers.
X = reshape([1 / 3, NaN, -0, realmin, 2^53, 6:21], 7, 3); column = @nirs4all.internal.column; bytes = {};
columns = {'target.a', column('target.a', [1 NaN 3]), 'metadata.site', column('metadata.site', {'north', '', ['bl' char([195 169])]})};
for most = [2 3 1000]
    path = fullfile(place, sprintf('%d.n4f', most));
    nirs4all.internal.writeFrame(path, struct('record', '{"a":1}', 'columns', {columns}, 'arrays', {{'x', X, 'none', zeros(3, 0)}}, 'view', uint8('rows')), most);
    bytes{end + 1} = nirs4all.internal.readBytes(path); frame = nirs4all.internal.readFrame(path, true, most); %#ok<AGROW>
    assert(isequal(typecast(frame.arrays{1}(:), 'uint64'), typecast(X(:), 'uint64')) && isequal(size(frame.arrays{2}), [3 0]));
    found = frame.tables(1).columns; assert(isequaln(found{1}, [1; NaN; 3]) && isequal(found{2}, {'north'; ''; ['bl' char([195 169])]}));
    assert(strcmp(frame.record, '{"a":1}') && isequal(char(frame.files(1).bytes(:).'), 'rows'));
end
assert(isequal(bytes{1}, bytes{2}, bytes{3}));
frame = nirs4all.internal.readFrame(path, false); assert(isempty(frame.arrays) && numel(frame.tables) == 1);
end

function cells_of_a_user()
assert(strcmp(kind('metadata.n', [1 NaN 3]), 'int') && strcmp(kind('metadata.n', [1.5 2]), 'f64') && strcmp(kind('target.n', [1 2]), 'f64'));
assert(strcmp(kind('metadata.ok', {true, [], false}), 'bool') && strcmp(kind('metadata.site', {'a', NaN, 'b'}), 'text'));
made = nirs4all.internal.column('metadata.ok', {true, [], false}); assert(isequal(made.cells, uint8([1; 255; 0])));
made = nirs4all.internal.column('metadata.site', {'b'; ''; 'a'; 'b'}); words = made.words; missing = intmax('uint32');
assert(made.cells(2) == missing && isequal(words(made.cells([1 3 4]) + 1), {'b', 'a', 'b'}));
% Whole numbers of 64 bits keep every digit.
made = nirs4all.internal.column('metadata.id', bitshift(int64(1), 60) + int64([1 2])); assert(all(ismember({'1152921504606846977', '1152921504606846978'}, made.words)));
% Cells of several kinds are JSON.
assert(strcmp(nirs4all.internal.column('metadata.mixed', {1, 'x', [], true}), '[1,"x",null,true]'));
refused(@() nirs4all.internal.column('target.a', [1 Inf]), 'infinite'); refused(@() nirs4all.internal.column('metadata.n', [1 Inf]), 'infinite');
end

function declared()
% The partitions put the rows in the order 4, 2, 1, 3.
X = [1 2; 3 NaN; 5 6; 7 8] / 3; order = [4 2 1 3]; site = {'north'; ''; 'south'; 'north'}; mixed = {1; 'x'; []; true};
data = nirs4all.dataset(X, struct('protein', [1 NaN 3 4], 'oil', [5 6 7 8]), 'sample_ids', {'plot a', 'plot b', 'plot c', 'plot d'}, 'name', 'wheat', 'task_type', 'regression', ...
    'metadata', struct('site', {site}, 'depth', [10 20 NaN 40], 'mixed', {mixed}), 'partition', struct('train', [4 2], 'test', [1 3]));
% Names and numbers are in the blocks of the file, and not in its JSON.
frame = nirs4all.internal.readFrame(data.file().at('data')); assert(isequaln(frame.arrays{1}, X));
for word = {'plot a', 'north', '0.3333'}, assert(isempty(strfind(frame.record, word{1}))); end %#ok<STREMP>
rows = nirs4all.rows(data); assert(isequal(rows.sample(:).', {'plot d', 'plot b', 'plot a', 'plot c'}) && isequal(rows.partition(:).', {'train', 'train', 'test', 'test'}));
assert(isequaln(nirs4all.x(data), X(order, :)) && isequaln(nirs4all.x_rows(data, {'plot c', 'plot b'}), X([3 2], :)));
assert(isequaln(nirs4all.y(data), [4 8; NaN 6; 1 5; 3 7]));
% Few whole numbers can be classes: without a task, y gives the number of each class, and raw the values.
bare = nirs4all.dataset(X, [10 30 20 30]); assert(isequal(nirs4all.y(bare), [0; 2; 1; 2]) && isequal(nirs4all.y(bare, struct('y', 'raw')), [10; 30; 20; 30]));
metadata = nirs4all.metadata(data); assert(isequal(metadata.site(:), site(order)) && isequaln(double(metadata.depth(:)), [40; 20; 10; NaN]));
assert(isequal(nirs4all.x(data, struct('site', 'north')), X([4 1], :)));
% The questions leave the one file of the dataset as it was.
frame = nirs4all.internal.readFrame(data.file().at('data')); assert(isempty(frame.files) && isequaln(frame.arrays{1}, X));

% The request of a call only names the file, and two calls name the same one.
flags = struct(); [first, flags] = nirs4all.internal.sent(data, flags); [second, flags] = nirs4all.internal.sent(data, flags);
assert(strcmp(first, '{"frame":0}') && strcmp(second, first) && numel(flags.data) == 1);

% Two sources, and a class for each row.
pair = nirs4all.dataset(struct('nir', X(:, [1 1]), 'raman', X(:, 1)), {'ripe'; 'green'; 'ripe'; 'ripe'}); info = nirs4all.dataset_summary(pair);
assert(isequal(cellfun(@(one) one.name, nirs4all.internal.cells(info.sources), 'UniformOutput', false), {'nir', 'raman'}) && isequal(nirs4all.x(pair), X(:, [1 1 1])));
end

function folds()
% Two halves, then the same halves again: metadata says which cross-validation a fold belongs to.
half = @(name, train, validation, turn) struct('fold_id', name, 'train_sample_ids', {train}, 'validation_sample_ids', {validation}, 'metadata', struct('repetition', turn));
mine = {half('a', {'s0', 's1'}, {'s2', 's3'}, 0), half('b', {'s2', 's3'}, {'s0', 's1'}, 0), half('c', {'s0', 's2'}, {'s1', 's3'}, 1), half('d', {'s1', 's3'}, {'s0', 's2'}, 1)};
bare = nirs4all.dataset((1:4).', 1:4);
for data = {nirs4all.dataset((1:4).', 1:4, 'folds', mine), nirs4all.set_folds(bare, mine)}
    info = nirs4all.dataset_summary(data{1}); assert(isfield(info.folds, 'metadata'), 'the folds have lost the number of their cross-validation');
    assert(isequal(arrayfun(@(one) one.metadata.repetition, info.folds(:).'), [0 0 1 1]));
    assert(isequal({info.folds.fold_id}, {'a', 'b', 'c', 'd'}) && isequal(cellstr(info.folds(3).validation_sample_ids(:)).', {'s1', 's3'}));
end
% The first dataset did not change.
info = nirs4all.dataset_summary(bare); assert(isempty(info.folds));
end

function written()
% The record of a dataset gives the same dataset.
X = [1 2; 3 4; 5 NaN] / 7; data = nirs4all.dataset(X, [1.5; NaN; 3], 'sample_ids', {'a', 'b', 'c'}, 'metadata', struct('site', {{'north', '', 'south'}}), 'wavelengths', [1100 1102]);
again = nirs4all.dataset(data.record); metadata = nirs4all.metadata(again);
assert(strcmp(again.record, data.record) && isequaln(nirs4all.x(again), X) && isequaln(nirs4all.y(again), [1.5; NaN; 3]) && isequal(metadata.site(:).', {'north', '', 'south'}));
end

function files(place)
% A configuration can name files, and hold matrices and tables.
path = fullfile(place, 'y.csv'); nirs4all.internal.writeBytes(path, uint8(sprintf('protein\n9.5\n10\n')));
data = nirs4all.dataset(struct('train_x', [1 2; 3 4], 'train_y', path, 'train_m', struct('site', {{'north', 'south'}})), [], 'sample_ids', {'a', 'b'});
metadata = nirs4all.metadata(data); rows = nirs4all.rows(data);
assert(isequal(nirs4all.x(data), [1 2; 3 4]) && isequal(nirs4all.y(data), [9.5; 10]) && isequal(metadata.site(:).', {'north', 'south'}) && isequal(rows.sample(:).', {'a', 'b'}));
end

function found = kind(name, values), made = nirs4all.internal.column(name, values); found = made.kind; end

function refused(call, text)
try, call(); catch problem, assert(~isempty(strfind(problem.message, text)), problem.message); return; end %#ok<STREMP>
error('expected a refusal: %s', text);
end
