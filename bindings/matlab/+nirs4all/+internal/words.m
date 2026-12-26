function values = words(values)
%WORDS Cells of metadata as text. A missing one is ''.
if islogical(values), values = num2cell(values); end
if isnumeric(values), values = num2cell(values); end
values = cellfun(@word, reshape(cellstrings(values), 1, []), 'UniformOutput', false);
end

function values = cellstrings(values)
if ~iscell(values), values = cellstr(values); end
end

function value = word(value)
if islogical(value) && isscalar(value), names = {'false', 'true'}; value = names{value + 1};
elseif isnumeric(value) && isscalar(value)
    if isnan(value), value = ''; elseif isinteger(value), value = sprintf('%d', value); else, value = sprintf('%.15g', value); end
elseif isempty(value), value = '';
end
value = char(value);
end
