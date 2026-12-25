% SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
% Exact numbers and shapes at the JSON boundary. No native runtime is needed.
function json_exact()
addpath(fullfile(fileparts(mfilename('fullpath')), '..'));

% typecast compares every bit, including the sign of zero.
bits = @(x) typecast(x(:), 'uint64');
special = [0 -0 realmin realmax -realmax eps pi 1/3 0.1 2^53 2^63 -2^64 1e19 1e-17 1e-300 pow2(1, -1074)];
state = 12345; wide = zeros(1, 4000);   % reproducible on every host
for i = 1:numel(wide)
    state = mod(16807 * state, 2147483647); mantissa = state / 2147483647 - 0.5;
    state = mod(16807 * state, 2147483647); wide(i) = mantissa * 10 ^ (mod(state, 600) - 300);
end
for values = {special, wide}
    text = nirs4all.nativeJSON(values{1});
    parsed = str2double(strsplit(text(2:end-1), ','));   % independent parser
    assert(isequal(bits(parsed), bits(values{1})));
    assert(isequal(bits(nirs4all.fromNativeJSON(text)), bits(values{1})));
end

% Integer classes keep every digit, also inside arrays.
assert(strcmp(nirs4all.nativeJSON(intmax('uint64') - uint64([0 1])), '[18446744073709551615,18446744073709551614]'));
assert(strcmp(nirs4all.nativeJSON(bitshift(int64(1), 53) + int64([1; 3])), '[9007199254740993,9007199254740995]'));

% Shapes: rows stay rows, also for one row, one column and sparse storage.
assert(strcmp(nirs4all.matrixJSON([1 2; 3 4]), '[[1,2],[3,4]]'));
assert(strcmp(nirs4all.matrixJSON([1 2]), '[[1,2]]'));
assert(strcmp(nirs4all.matrixJSON([1; 2]), '[[1],[2]]'));
assert(strcmp(nirs4all.matrixJSON(sparse([0 2; 3 0])), '[[0,2],[3,0]]'));
assert(strcmp(nirs4all.matrixJSON(zeros(0, 3)), '[]'));
assert(strcmp(nirs4all.nativeJSON(nirs4all.matrixRows([1; 2])), '[[1],[2]]'));
assert(strcmp(nirs4all.nativeJSON(nirs4all.matrixRows([1 2])), '[[1,2]]'));
assert(strcmp(nirs4all.nativeJSON(struct('a', {{}}, 'b', [], 'c', '', 'd', [true false], 'e', {{5}})), ...
    '{"a":[],"b":[],"c":"","d":[true,false],"e":[5]}'));
keyed = containers.Map(); keyed('cal.s0') = 1.5;
assert(strcmp(nirs4all.nativeJSON(keyed), '{"cal.s0":1.5}'));

% The page function keeps one new sample and one band as rows.
here = fileparts(mfilename('fullpath')); folder = tempname(); mkdir(folder);
page = fileread(fullfile(here, '..', '..', '..', 'docs', 'getting_started.md'));
out = fopen(fullfile(folder, 'write_record.m'), 'w'); fputs(out, regexp(page, 'function write_record.*?\n(?=```)', 'match', 'once')); fclose(out);
addpath(folder); file = fullfile(folder, 'record.json');
write_record(file, {'n1'}, [1.5 2.5]); text = fileread(file);
assert(~isempty(strfind(text, '"shape":[1,2],"values":[[1.5,2.5]]')) && ~isempty(strfind(text, '"fold_ids":[null]')));
write_record(file, {'s1'; 's2'}, [1.5; 2.5], [3; 4]); text = fileread(file);
assert(~isempty(strfind(text, '"shape":[2,1],"values":[[1.5],[2.5]]')) && ~isempty(strfind(text, '"fold_ids":[null,null]')));
rmpath(folder); delete(fullfile(folder, 'write_record.m')); delete(file); rmdir(folder);

% Missing values are explicit.
refuses(@() nirs4all.nativeJSON([1 NaN]), 'nirs4all:NativeJSON');
refuses(@() nirs4all.nativeJSON(Inf, true), 'nirs4all:NativeJSON');
assert(strcmp(nirs4all.nativeJSON([1 NaN], true), '[1,null]'));
refuses(@() nirs4all.featuresJSON([1 NaN]), 'nirs4all:Features');
refuses(@() nirs4all.featuresJSON([true false]), 'nirs4all:Features');

% Text IDs in every host form; numbers are not identities.
for ids = {{'a'; 'b'}, {'a', 'b'}, ['a'; 'b']}
    assert(strcmp(nirs4all.sampleIdsJSON(ids{1}), '["a","b"]'));
end
assert(strcmp(nirs4all.sampleIdsJSON('one'), '["one"]'));
refuses(@() nirs4all.sampleIdsJSON([1 2]), 'nirs4all:SampleIds');

% Same structure as jsondecode when digits appear in keys and strings.
documents = {'5', '-1.5e-3', '"a1"', 'true', 'null', '[]', '{}', '[1,null,2]', '[null,null]', ...
    '{"a1":3,"b":"x\\","c":[true,false,12],"d":"q\"7\"","e":1E+2}', '[[1,2],[3]]', '[[[1,2]],[[3,4]]]', ...
    '[[true],[false]]', '[[1,null],[2,3]]', '[{"x":1},{"x":2.5}]', '[{"x":1},{"y":-2}]', '["1e5"]', ...
    sprintf('{\n  "a": 12,\n  "b": [1.5,\n 2]\n}')};
for i = 1:numel(documents)
    assert(isequaln(nirs4all.fromNativeJSON(documents{i}), jsondecode(documents{i})), documents{i});
end

% YAML and JSON definitions display the same recipe.
newlineText = char(10);
yaml = strjoin({'pipeline:', '- class: n4m.SavitzkyGolay', '  params:', '    window_length: 5  # points', ...
    '    note: ~', '- model:', '    class: n4m.PLSRegression', '    params: {}', '  _range_: [1, 3, 1]', ...
    '  param: n_components', 'name: "a: # b"', ''}, newlineText);
expected = struct('pipeline', {{struct('class', 'n4m.SavitzkyGolay', 'params', struct('window_length', 5, 'note', [])), ...
    struct('model', struct('class', 'n4m.PLSRegression', 'params', struct()), '_range_', [1 3 1], 'param', 'n_components')}});
definition = nirs4all.loadPipelineDefinition(yaml);
assert(isequal(definition.pipeline, expected.pipeline));
assert(strcmp(definition.name, 'a: # b'));
indented = regexprep(yaml, '\n(- |  )', '\n    $1');
definition = nirs4all.loadPipelineDefinition(indented);
assert(isequal(definition.pipeline, expected.pipeline));
% One-line collections and quotes. PyYAML 6 reads the same values.
flow = strjoin({'pipeline:', '  - class: a.B', '    grid: [[1, 2], [3, 4]]', '    q: "a\tb"', ...
    '    s: {a: [1, 2], b: {c: ''x, y''}, d: null}', '    t: [''a, b'', c]', '    f: ''it''''s'' # note', '    h: {}', ''}, newlineText);
definition = nirs4all.loadPipelineDefinition(flow); step = definition.pipeline{1};
assert(isequal(step.grid, {[1 2], [3 4]}) && strcmp(step.q, sprintf('a\tb')) && isequal(step.t, {'a, b', 'c'}));
assert(isequal(step.s, struct('a', [1 2], 'b', struct('c', 'x, y'), 'd', [])));
assert(strcmp(step.f, 'it''s') && isequal(step.h, struct()));
% Loaded since 0.10.0: tags and aliases stay text, the last of two equal keys is kept.
definition = nirs4all.loadPipelineDefinition(strjoin({'pipeline:', '  - class:a.B', '    k:3', '    k: 4', ...
    '    tag: !!str x', '    ref: *y', ''}, newlineText));
assert(isequal(definition.pipeline, {struct('class', 'a.B', 'k', 4, 'tag', '!!str x', 'ref', '*y')}));
refuses(@() nirs4all.loadPipelineDefinition(['pipeline:' newlineText '  - a: 1' newlineText '   b: 2' newlineText]), 'nirs4all:InvalidYaml');
% A tensor keeps every dimension, also those of size one.
assert(strcmp(nirs4all.nativeJSON(reshape(1:4, [2 1 2])), '[[[1,3]],[[2,4]]]'));
disp('json_exact: exact numbers, integers, shapes and definitions; no fits.');
end

function refuses(call, identifier)
try
    call();
catch err
    assert(strcmp(err.identifier, identifier), err.message);
    return
end
error('nirs4all:testFailed', 'Expected refusal %s', identifier);
end
