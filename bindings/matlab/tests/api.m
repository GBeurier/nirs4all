function api()
%API Check the public functions and their arguments against Core.
root = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
table = jsondecode(fileread(fullfile(root, 'conformance', 'api.yaml')));
for item = fieldnames(table.functions).'
    name = item{1}; spec = table.functions.(name);
    path = which(['nirs4all.' name]);
    assert(~isempty(path), name);
    source = fileread(path);
    signature = regexp(source, ['^function [^\n]*?' name '\(([^)]*)\)'], 'tokens', 'once');
    defaults = regexp(source, 'if nargin < (\d+)[^,]*, (\w+) = ([^;]+);', 'tokens');
    values = cellfun(@(v) [v{1} ':' v{2} '=' v{3}], defaults, 'UniformOutput', false);
    expected = '';
    if isfield(spec, 'octave_defaults'), expected = spec.octave_defaults; end
    assert(strcmp(strjoin(values, ' '), expected), name);
    actual = strrep(signature{1}, ', ', ' ');
    expected = '';
    if isfield(spec, 'octave'), expected = spec.octave;
    elseif ~isempty(spec.arguments), expected = strjoin(regexprep(spec.arguments, ':.*', ''), ' '); end
    assert(strcmp(actual, expected), name);
end
assert(isequal(sort(properties(nirs4all.session())), sort(table.functions.session.fields)));
step = nirs4all.operator('n4m:preprocessing.scatter.snv');
assert(isequal(sort(fieldnames(step)), sort(table.functions.operator.fields)));
end
