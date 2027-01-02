function api()
%API Check the public functions, the objects and their arguments against Core.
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
for kind = fieldnames(table.objects).', object(kind{1}, table.objects.(kind{1}), table.functions); end
disp('api: the functions and the objects have the names and the arguments of Core.');
end

function object(kind, spec, functions)
% The properties of an object, and its methods with their arguments and their options.
source = @(name) regexprep(fileread(which(['nirs4all.internal.' name])), '\n *%[^\n]*', ''); own = source(kind);
blocks = regexp(own, '\n    properties(?! \((?:Access = private|Hidden))[^\n]*\n(.*?)\n    end', 'tokens');
names = regexp(strjoin([{''} blocks{:}], newline), '(?<=^|\n) *(\w+)', 'tokens'); same([{} names{:}], allowed(spec.properties), kind);
blocks = regexp(own, '\n    methods\n(.*?)\n    end', 'tokens');
found = regexp([blocks{1}{1} newline], ' {8}function (?![^\n]* = get\.)(?:[^\n=]*= )?(\w+)(?:\(([^)]*)\))?(.*?)(?=\n {8}function |$)', 'tokens');
found = found(~cellfun(@(one) any(strcmp(one{1}, {kind, 'disp', 'numel', 'length', 'end', 'numArgumentsFromSubscript', 'subsref'})), found));
same(cellfun(@(one) one{1}, found, 'UniformOutput', false), allowed(spec.methods), kind);
for one = found
    [name, signature, code] = one{1}{:}; wanted = regexprep(cellstr(spec.methods.(name).arguments), ':.*', '').'; wanted = wanted(~cellfun(@isempty, wanted));
    given = setdiff(strsplit(signature, ', '), {'self', 'varargin', ''}); more = any(ismember(wanted, {'options', 'conditions'}));
    wanted = setdiff(wanted, {'options', 'conditions'});
    if isfield(spec.methods.(name), 'xFunction')   % jsondecode renames the field function
        % The function has the options, and its arguments are checked above.
        assert(~isempty(regexp(code, ['= nirs4all\.' name '\(self, ' signature(7:end - 8) 'varargin\{:\}\)'], 'once')), [kind '.' name]);
        given = regexprep(functions.(name).arguments(2:end).', ':.*', '');
    elseif strcmp(name, 'average_scans'), given = options_of(source('averaging'));
    elseif strcmp(name, 'chart'), code = source('chartOf');
    elseif strcmp(name, 'export_model'), given = [given options_of(source('exportModel'))]; %#ok<AGROW>
    elseif ~more, given = [given options_of(code)]; %#ok<AGROW>
    end
    if more, given = [given wanted(cellfun(@(word) ~isempty(strfind(code, ['''' word ''''])), wanted))]; assert(all(ismember(wanted, given)), [kind '.' name]); %#ok<STREMP,AGROW>
    else, same(given, wanted, [kind '.' name]); end
end
end

function names = options_of(code)
names = regexp(code, '(?:given\(|asked\(''\w+'', )\{([^}]*)\}', 'tokens', 'once');
if ~isempty(names), names = regexp(names{1}, '''(\w+)''', 'tokens'); names = [names{:}]; end
end

function names = allowed(members)
% The members that this language has.
names = {}; if isempty(members), return; end
names = fieldnames(members).';
names = names(cellfun(@(name) ~isfield(members.(name), 'languages') || any(strcmp(members.(name).languages, 'octave')), names));
end

function same(found, wanted, what)
assert(isempty(setxor(found, wanted)), '%s has%s, and Core%s', what, sprintf(' %s', found{:}), sprintf(' %s', wanted{:}));
end
