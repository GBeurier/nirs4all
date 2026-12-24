function definition = loadPipelineDefinition(source)
%LOADPIPELINEDEFINITION Load a nirs4all JSON/YAML pipeline definition.

[originalSource, extension] = nirs4all.pipelineSource(source);
if ischar(originalSource)
    data = parsePipelineText(originalSource, extension);
else
    data = originalSource;
end
original = data;
data = normalizePipelineRoot(data);

if ~isfield(data, 'pipeline') || ~(iscell(data.pipeline) || isstruct(data.pipeline))
    error('nirs4all:InvalidPipeline', ...
        'Pipeline definition key ''pipeline'' or ''steps'' must contain a list of steps.');
end

pipeline = stripComments(coerceStepList(data.pipeline));

definition = struct();
definition.source = originalSource;
definition.original_root = original;
definition.name = getFieldOrDefault(data, 'name', 'pipeline');
definition.description = getFieldOrDefault(data, 'description', '');
if isfield(data, 'random_state') && isnumeric(data.random_state)
    definition.random_state = data.random_state;
end
definition.pipeline = pipeline;
end

function steps = coerceStepList(value)
if iscell(value)
    steps = value;
    return
end
if isstruct(value)
    steps = num2cell(value);
    return
end
error('nirs4all:InvalidPipeline', ...
    'Pipeline definition key ''pipeline'' or ''steps'' must contain a list of steps.');
end

function data = parsePipelineText(text, extension)
trimmed = strtrim(text);
if strcmp(extension, '.json') || (~isempty(trimmed) && any(trimmed(1) == '[{'))
    if exist('OCTAVE_VERSION', 'builtin')
        data = nirs4all.fromNativeJSON(text, 'makeValidName', false);
    else
        data = nirs4all.fromNativeJSON(text);
    end
    if ~isempty(trimmed) && trimmed(1) == '[' && isstruct(data)
        data = num2cell(data);
    end
    return
end

if strcmp(extension, '.yaml') || strcmp(extension, '.yml') || ~isempty(trimmed)
    data = parsePortableYaml(text);
    return
end

error('nirs4all:InvalidPipeline', 'Pipeline definition is empty.');
end

function data = normalizePipelineRoot(data)
if iscell(data)
    data = struct('pipeline', {data});
    return
end

if isstruct(data)
    if numel(data) > 1
        data = struct('pipeline', {num2cell(data)});
        return
    end
    if isfield(data, 'pipeline')
        return
    end
    if isfield(data, 'steps')
        data.pipeline = data.steps;
        return
    end
end

error('nirs4all:InvalidPipeline', ...
    'Invalid pipeline definition format. Expected a list or mapping with a ''pipeline'' or ''steps'' key.');
end

function value = stripComments(value)
if isnumeric(value) && isvector(value)
    value = value(:).';
    return
end

if iscell(value)
    output = {};
    for idx = 1:numel(value)
        item = value{idx};
        if isCommentStep(item)
            continue
        end
        output{end + 1} = stripComments(item); %#ok<AGROW>
    end
    value = output;
    return
end

if isstruct(value)
    if isfield(value, '_comment')
        value = rmfield(value, '_comment');
    end
    for idx = 1:numel(value)
        item = value(idx);
        fields = fieldnames(item);
        for fieldIdx = 1:numel(fields)
            item.(fields{fieldIdx}) = stripComments(item.(fields{fieldIdx}));
        end
        value(idx) = item;
    end
end
end

function yes = isCommentStep(value)
yes = isstruct(value) && numel(value) == 1 && numel(fieldnames(value)) == 1 && isfield(value, '_comment');
end

function value = getFieldOrDefault(data, field, defaultValue)
if isfield(data, field)
    value = data.(field);
    if isstring(value)
        value = char(value);
    end
else
    value = defaultValue;
end
end

function data = parsePortableYaml(text)
% Block and one-line mappings and sequences. This is a display: tags, anchors and
% aliases stay text, and runPortablePipeline submits the original text to the owner.
raw = regexp(text, '\r\n|\n|\r', 'split');
lines = struct('indent', {}, 'text', {});
for i = 1:numel(raw)
    body = strtrim(stripYamlComment(raw{i}));
    if isempty(body) || strcmp(body, '---'), continue; end
    lines(end + 1) = struct('indent', find(raw{i} ~= ' ', 1) - 1, 'text', body); %#ok<AGROW>
end
if isempty(lines), error('nirs4all:InvalidPipeline', 'Pipeline definition is empty.'); end
[data, lines] = parseYamlNode(lines);
if ~isempty(lines), error('nirs4all:InvalidYaml', 'Invalid YAML indentation: %s', lines(1).text); end
end

function line = stripYamlComment(line)
quoted = '';
for i = 1:numel(line)
    if ~isempty(quoted)
        if line(i) == quoted, quoted = ''; end
    elseif any(line(i) == '''"') && (i == 1 || any(line(i - 1) == ' [,{'))
        quoted = line(i);
    elseif line(i) == '#' && (i == 1 || line(i - 1) == ' ')
        line = line(1:i - 1); return
    end
end
end

function [value, lines] = parseYamlNode(lines)
indent = lines(1).indent;
if isYamlItem(lines(1).text)
    value = {};
    while ~isempty(lines) && lines(1).indent == indent && isYamlItem(lines(1).text)
        rest = strtrim(lines(1).text(2:end));
        if isempty(rest)
            lines(1) = [];
            if isempty(lines) || lines(1).indent <= indent, item = [];
            else, [item, lines] = parseYamlNode(lines); end
        elseif isYamlItem(rest) || ~isempty(splitYamlKey(rest)) || (numel(lines) > 1 && lines(2).indent > indent)
            lines(1).indent = indent + find(lines(1).text(2:end) ~= ' ', 1);
            lines(1).text = rest;
            [item, lines] = parseYamlNode(lines);
        else
            item = parseYamlScalar(rest); lines(1) = [];
        end
        value{end + 1} = item; %#ok<AGROW>
    end
    return
end
value = struct();
while ~isempty(lines) && lines(1).indent == indent && ~isYamlItem(lines(1).text)
    [key, rest] = splitYamlKey(lines(1).text);
    if isempty(key)   % "key:value" without a space
        parts = regexp(lines(1).text, '^([^:]+):(.*)$', 'tokens', 'once');
        if isempty(parts), error('nirs4all:InvalidYaml', 'Invalid YAML line: %s', lines(1).text); end
        key = strtrim(parts{1}); rest = strtrim(parts{2});
    end
    lines(1) = [];
    if strcmp(rest, '>-')
        parts = {};
        while ~isempty(lines) && lines(1).indent > indent
            parts{end + 1} = lines(1).text; lines(1) = []; %#ok<AGROW>
        end
        value.(key) = strjoin(parts, ' ');
    elseif ~isempty(rest)
        value.(key) = parseYamlScalar(rest);
    elseif ~isempty(lines) && (lines(1).indent > indent || ...
            (lines(1).indent == indent && isYamlItem(lines(1).text)))
        [value.(key), lines] = parseYamlNode(lines);
    else
        value.(key) = [];
    end
end
end

function yes = isYamlItem(text)
yes = strcmp(text, '-') || strncmp(text, '- ', 2);
end

function [key, rest] = splitYamlKey(text)
key = ''; rest = '';
parts = regexp(text, '^("[^"]*"|''[^'']*''|[^"''\[{].*?)\s*:(\s.*)?$', 'tokens', 'once');
if isempty(parts), return; end
key = parts{1};
if any(key(1) == '''"'), key = key(2:end - 1); end
if numel(parts) > 1, rest = strtrim(parts{2}); end
end

function value = parseYamlScalar(raw)
if raw(1) == '[' && raw(end) == ']'
    parts = splitYamlFlow(raw(2:end - 1));
    if isempty(parts), value = []; return; end
    value = cellfun(@(item) parseYamlScalar(item), parts, 'UniformOutput', false);
    if all(cellfun(@isnumeric, value)) && all(cellfun(@isscalar, value)), value = [value{:}]; end
elseif raw(1) == '{' && raw(end) == '}'
    parts = splitYamlFlow(raw(2:end - 1)); value = struct();
    for i = 1:numel(parts)
        [key, rest] = splitYamlKey(parts{i});
        if isempty(key), value = raw; return; end
        if isempty(rest), value.(key) = []; else, value.(key) = parseYamlScalar(rest); end
    end
elseif numel(raw) > 1 && raw(1) == '''' && raw(end) == ''''
    value = strrep(raw(2:end - 1), '''''', '''');
elseif numel(raw) > 1 && raw(1) == '"' && raw(end) == '"'
    value = raw(2:end - 1);
    if any(value == '\'), try, value = jsondecode(raw); catch, end, end
elseif ~isempty(regexp(raw, ['^([-+]?(0[0-9_]+|[0-9]+_[0-9_]*(\.[0-9_]*)?|[0-9]+\.[0-9]*_[0-9_]*|[0-9][0-9_]*(:[0-5]?[0-9])+(\.[0-9_]*)?)' ...
        '|yes|Yes|YES|no|No|NO|on|On|ON|off|Off|OFF)$'], 'once'))
    error('nirs4all:InvalidYaml', ['ambiguous YAML value ''%s'': write a number in plain decimal digits, ' ...
        'a Boolean as true or false, and a text in quotes'], raw);
elseif any(strcmp(raw, {'null', 'Null', 'NULL', '~'}))
    value = [];
elseif strcmpi(raw, 'true') || strcmpi(raw, 'false')
    value = strcmpi(raw, 'true');
elseif ~isempty(regexp(raw, '^[-+]?(\.\d+|\d+(\.\d*)?)([eE][-+]?\d+)?$', 'once'))
    value = str2double(raw);
else
    value = raw;
end
end

function parts = splitYamlFlow(text)
% Items between the commas that are outside quotes and nested brackets.
quote = ''; depth = 0; cuts = 0;
for i = 1:numel(text)
    if ~isempty(quote)
        if text(i) == quote, quote = ''; end
    elseif any(text(i) == '''"'), quote = text(i);
    elseif any(text(i) == '[{'), depth = depth + 1;
    elseif any(text(i) == ']}'), depth = depth - 1;
    elseif text(i) == ',' && depth == 0, cuts(end + 1) = i; %#ok<AGROW>
    end
end
cuts(end + 1) = numel(text) + 1;
parts = arrayfun(@(k) strtrim(text(cuts(k) + 1:cuts(k + 1) - 1)), 1:numel(cuts) - 1, 'UniformOutput', false);
parts = parts(~cellfun(@isempty, parts));
end
