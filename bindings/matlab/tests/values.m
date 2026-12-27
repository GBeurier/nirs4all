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
names = @(ids, n) nirs4all.internal.sampleNames(ids, n, 'sampleIds');
for ids = {{'a'; 'b'}, {'a', 'b'}, ['a'; 'b']}, assert(isequal(names(ids{1}, 2), {'a', 'b'})); end
assert(isequal(names([bitshift(int64(1), 53) + int64(1), int64(2)], 2), {'9007199254740993', '2'}));
refused(@() names({'a'}, 2), 'has 1 names for 2 rows'); refused(@() names([1.5 2], 2), 'whole numbers'); refused(@() names({'a', ' '}, 2), 'without a name');

% A record of IO: missing spectra and targets, classes, names in UTF-8.
data = nirs4all.dataset([1 NaN; 3 4], {['bl' char([195 169])]; 'orge'}, 'sampleIds', {'x', 'y'}, 'metadata', struct('site', {{'n'; ''}}), 'wavelengths', [1100 1102]);
record = jsondecode(data.record); source = record.dataset.sources(1);
assert(isnan(source.array.values(1, 2)) && source.array.values(2, 2) == 4 && isequal(source.axis_coordinates.feature(:).', [1100 1102]));
assert(strcmp(record.dataset.task_type, 'classification'));
data = nirs4all.dataset([1 2; 3 4], [NaN; 2]); record = jsondecode(data.record);
assert(~isfield(record.dataset, 'task_type') && isequal(record.dataset.target_mask.values(:).', [false true]) && isequal(record.dataset.sample_ids(:).', {'s0', 's1'}));
refused(@() nirs4all.dataset([1 2; 3 4], [1; 2; 3]), '3');
refused(@() nirs4all.dataset([1 2; 3 4], [1; 2], 'groups', {'a'}), 'groups');
refused(@() nirs4all.dataset([1 2; 3 4], [1; 2], 'colour', 1), 'colour');
if isempty(getenv('NIRS4ALL_CORE_CLI')), disp('values: without the program of Core'); return; end

% Core gives back every digit, and names in UTF-8.
digits = [1 / 3, 1 + 2^-52, 2^-60, pi * 1e-300]; name = ['bl' char([195 169]) '"1"'];
back = nirs4all.changeSpectra({nirs4all.dataset(digits, 1, 'sampleIds', {name})}, struct('kind', 'spectral_offset', 'severity', 0));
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
