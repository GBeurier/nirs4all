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
    if any(strcmp(name, {'run', 'dataset', 'explain', 'generate', 'compare_preprocessings', 'calibrate', 'calibrate_predictions', 'robustness', 'robustness_report', 'retrain', 'expand_recipe', 'generate_variants'}))
        pattern = '(?:options\(|defaults = )';
        if any(strcmp(name, {'expand_recipe', 'generate_variants'}))
            source = fileread(which('nirs4all.internal.expand'));
        elseif any(strcmp(name, {'calibrate', 'calibrate_predictions'}))
            source = [source fileread(which('nirs4all.internal.calibrationOptions'))];
            pattern = '(?:calibrationOptions\(|extra = |known = )';
        end
        source = regexprep(source, '\.\.\.\s*', '');
        options = regexp(source, [pattern 'struct\((.*?)\)(?:, varargin\)|;)'], 'tokens');
        pairs = regexp(strjoin([options{:}], ', '), '''(\w+)'',\s*([^,]+)', 'tokens');
        if strcmp(name, 'expand_recipe')
            assert(~isempty(strfind(source, 'defaults.changes = false')));
            pairs{end + 1} = {'changes', 'false'};
        end
        args = spec.arguments(numel(strsplit(actual)):end);
        assert(numel(args) == numel(pairs), name);
        for k = 1:numel(pairs)
            key = pairs{k}{1}; value = pairs{k}{2};
            if any(strcmp(value, {'[]', '{{}}', 'struct()', ''''''})), value = 'null';
            elseif strcmp(value, '''of the recipe'''), value = 'recipe';
            else, value = strrep(value, '''', '"'); end
            if strcmp(name, 'run') && strcmp(key, 'name'), value = '""'; end
            assert(any(strcmp(regexprep(args, ':\w+=', '='), [key '=' value])), [name '.' key]);
        end
    end
end
assert(isequal(sort(properties(nirs4all.session())), sort(table.functions.session.fields)));
step = nirs4all.operator('n4m:preprocessing.scatter.snv');
assert(isequal(sort(fieldnames(step)), sort(table.functions.operator.fields)));
end
