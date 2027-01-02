function pairs = conditions(values)
%CONDITIONS The names and the JSON texts of the conditions of a filter, which are pairs of a name and a value.
%   A value is one value, a list, a pattern as 'SNV*', or limits as struct('min', 0.1, 'max', 2). [] and NaN ask for
%   what has no value. params, scores, choices and metadata take a struct, a containers.Map, or pairs in a cell array.
if mod(numel(values), 2), error('nirs4all:Argument', 'Give the conditions in pairs: a name and a value'); end
pairs = values;
for i = 1:2:numel(values)
    if any(strcmp(values{i}, {'params', 'scores', 'choices', 'metadata'})), pairs{i + 1} = record(values{i + 1}); else, pairs{i + 1} = condition(values{i + 1}); end
end
end

function text = record(value)
if isa(value, 'containers.Map'), names = value.keys(); value = value.values();
elseif isstruct(value), names = fieldnames(value).'; value = struct2cell(value).';
elseif iscell(value) && mod(numel(value), 2) == 0, names = value(1:2:end); value = value(2:2:end);
else, error('nirs4all:Argument', 'Give params, scores, choices and metadata as a struct or as pairs in a cell array');
end
pairs = [names; cellfun(@condition, value, 'UniformOutput', false)]; text = nirs4all.internal.object(pairs{:});
end

function text = condition(value)
if iscell(value) || isnumeric(value) && numel(value) > 1, text = nirs4all.internal.list(value);
elseif isempty(value), text = 'null';
else, text = nirs4all.internal.toJSON(value, true); end
end
