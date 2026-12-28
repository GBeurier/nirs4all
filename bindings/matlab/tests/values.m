function values()
% Numbers, names, missing values and shapes on their way to Core. The last test needs its program.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
json = @(varargin) nirs4all.internal.toJSON(varargin{:}); matrix = @nirs4all.internal.matrixJSON;
bits = @(x) typecast(x(:), 'uint64');   % also the sign of zero

special = [0 -0 realmin realmax -realmax eps pi 1/3 0.1 2^53 2^63 -2^64 1e19 1e-17 1e-300 pow2(1, -1074)];
text = json(special); parsed = str2double(strsplit(text(2:end-1), ','));   % an independent parser
assert(isequal(bits(parsed), bits(special)) && isequal(bits(nirs4all.internal.fromJSON(text)), bits(special)));
assert(strcmp(json(intmax('uint64') - uint64([0 1])), '[18446744073709551615,18446744073709551614]'));
assert(strcmp(json(bitshift(int64(1), 53) + int64([1; 3])), '[9007199254740993,9007199254740995]'));

% Rows stay rows, also one row, one column and sparse values.
assert(strcmp(matrix([1 2; 3 4]), '[[1,2],[3,4]]') && strcmp(matrix([1 2]), '[[1,2]]') && strcmp(matrix([1; 2]), '[[1],[2]]'));
assert(strcmp(matrix(sparse([0 2; 3 0])), '[[0,2],[3,0]]'));
assert(strcmp(json(struct('a', {{}}, 'b', [], 'c', '', 'd', [true false], 'e', {{5}})), '{"a":[],"b":[],"c":"","d":[true,false],"e":[5]}'));
refused(@() json([1 NaN]), 'finite'); assert(strcmp(json([1 NaN], true), '[1,null]'));

% The names of rows in every form of the language.
names = @(ids) nirs4all.internal.nameList(ids, 'sample_ids');
for ids = {{'a'; 'b'}, {'a', 'b'}, ['a'; 'b']}, assert(strcmp(names(ids{1}), '["a","b"]')); end
assert(strcmp(names([bitshift(int64(1), 53) + int64(1), int64(2)]), '["9007199254740993","2"]')); refused(@() names([1.5 2]), 'whole numbers');
if isempty(getenv('NIRS4ALL_CORE_CLI')), disp('values: without the program of Core'); return; end

read = @(data) jsondecode(data.record);

% A record of IO: missing spectra and targets, classes, names in UTF-8.
data = nirs4all.dataset([1 NaN; 3 4], {['bl' char([195 169])]; 'orge'}, 'sample_ids', {'x', 'y'}, 'metadata', struct('site', {{'n'; ''}}), 'wavelengths', [1100 1102]);
record = jsondecode(data.record); source = record.dataset.sources(1);
assert(isnan(source.array.values(1, 2)) && source.array.values(2, 2) == 4 && isequal(source.axis_coordinates.feature(:).', [1100 1102]));
assert(strcmp(record.dataset.task_type, 'classification'));
data = nirs4all.dataset([1 2; 3 4], [NaN; 2]); record = jsondecode(data.record);
assert(isempty(record.dataset.task_type) && isequal(record.dataset.target_mask.values(:).', [false true]) && isequal(record.dataset.sample_ids(:).', {'s0', 's1'}));
refused(@() nirs4all.dataset([1 2; 3 4], [1; 2; 3]), 'same number of rows'); refused(@() nirs4all.dataset([1 2; 3 4], [], 'sample_ids', {'a'}), '2 samples need one sample id each, got 1');
refused(@() nirs4all.dataset([1 2; 3 4], [1; 2], 'groups', {'a'}), 'groups');
refused(@() nirs4all.dataset([1 2; 3 4], [1; 2], 'colour', 1), 'colour');
record = read(nirs4all.dataset([1e17 2^60], 2^62)); assert(isequal(record.dataset.sources(1).array.values(:).', [1e17 2^60]) && record.dataset.y.values == 2^62);
record = read(nirs4all.dataset([1 2; 3 4], [true; false])); assert(isequal(record.dataset.y.values(:).', {'true', 'false'}));

% IO reads files, and has the rules on groups and partitions.
folder = tempname(); mkdir(folder); cleanup = onCleanup(@() rmdir(folder, 's')); put = @(name, text) nirs4all.internal.writeBytes(fullfile(folder, name), uint8(text));
put('wheat.csv', sprintf('1100,1102,protein\n0.1,0.2,9\n0.3,0.4,10\n0.5,0.6,11\n')); put('X.csv', sprintf('a;b\n1;2\n3;4\n')); put('y.csv', sprintf('y\n1\n2\n'));
record = read(nirs4all.dataset(fullfile(folder, 'wheat.csv'), [], 'target', 'protein', 'sample_ids', {'p', 'q', 'r'}));
assert(strcmp(record.dataset.name, 'wheat') && isequal(record.dataset.y.values(:).', 9:11) && isequal(record.dataset.sample_ids(:).', {'p', 'q', 'r'}));
record = read(nirs4all.dataset(struct('train_x', fullfile(folder, 'X.csv'), 'train_y', fullfile(folder, 'y.csv')))); assert(isequal(record.dataset.y.values(:).', [1 2]));
refused(@() nirs4all.dataset(fullfile(folder, 'none.csv')), 'there is no file');
X = [1 2; 3 4; 5 6]; lastwarn('');
record = read(nirs4all.dataset(X, [1 2 3], 'groups', {'a', '', ''})); groups = record.dataset.groups.values;
assert(strcmp(groups{2}, groups{3}) && ~isempty(strfind(lastwarn(), '2 of 3 training rows have no label'))); %#ok<STREMP>
record = read(nirs4all.dataset(X, [1 2 3], 'partition', struct('test', 1, 'train', 2:3)));
assert(isequal(record.dataset.partitions.values(:).', {'test', 'train', 'train'}) && isequal(record.dataset.y.values(:).', [1 2 3]));
folds = struct('fold_id', 'mine', 'train_sample_ids', {{'s0', 's1'}}, 'validation_sample_ids', {{'s2'}}); data = nirs4all.dataset(X, [1 2 3], 'folds', folds);
found = jsondecode(data.beside.folds); assert(strcmp(found.fold_id, 'mine') && isequal(cellstr(found.validation_sample_ids), {'s2'}));
refused(@() nirs4all.dataset(data.record, [1 2 3]), 'already holds');

named = nirs4all.dataset(data, [], 'name', 'new');
info = nirs4all.dataset_summary(named);
assert(strcmp(info.name, 'new') && strcmp(info.folds.fold_id, 'mine'));
ids = bitshift(uint64(1), 53) + uint64([1 2]);
pair = nirs4all.dataset(struct('A', [1;2], 'B', [11;12]), [], 'sample_ids', ids);
assert(isequal(nirs4all.x_rows(pair, ids), [1 11; 2 12]));
more = nirs4all.add_samples(pair, struct('B', 13, 'A', 3));
copy = nirs4all.augment_samples(more, struct('B', 14, 'A', 4), 'noise', struct('sample', ids(1)));
assert(isequal(nirs4all.x(copy), [1 11; 2 12; 3 13; 4 14]));

% Positions index the original Octave matrix, including a selection of one row.
block = [1/3 1e17; pi 1e-300];
marked = nirs4all.set_tag(nirs4all.dataset(block), 'checked', {'s1'}, true);
selected = nirs4all.rows(marked, struct('checked', true));
assert(isequal(selected.position, 2));
assert(isequal(nirs4all.x_rows(marked, {'s1', 's0'}), block(2:-1:1, :)));
assert(isequal(nirs4all.x(marked, struct('checked', true)), block(selected.position, :)));

% Core gives back every digit, and names in UTF-8.
digits = [1 / 3, 1 + 2^-52, 2^-60, pi * 1e-300]; name = ['bl' char([195 169]) '"1"'];
back = nirs4all.change_spectra({nirs4all.dataset(digits, 1, 'sample_ids', {name})}, struct('kind', 'spectral_offset', 'severity', 0));
record = nirs4all.internal.fromJSON(back{1});
assert(isequal(bits(record.dataset.sources(1).array.values), bits(digits)) && isequal(cellstr(record.dataset.sample_ids), {name}));
% A step names its method as a class, and a stack keeps its own.
stack = struct('method_id', 'models.ensembles.moment_stack', 'bases', {{struct('method_id', 'models.regularized.ridge', 'role', 'regressor')}});
found = jsondecode(nirs4all.internal.recipeText(stack)); assert(strcmp(found.method_id, stack.method_id) && strcmp(found.bases.method_id, 'models.regularized.ridge'));
found = jsondecode(nirs4all.internal.recipeText({struct('method_id', 'models.regularized.ridge')})); assert(strcmp(found.class, 'n4m:models.regularized.ridge'));
disp('values: numbers, names, missing values and shapes are exact.');
end

function refused(call, text)
try, call(); catch problem, assert(~isempty(strfind(problem.message, text)), problem.message); return; end %#ok<STREMP>
error('expected a refusal: %s', text);
end
