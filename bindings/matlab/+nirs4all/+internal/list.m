function text = list(value)
%LIST JSON list of a vector, a cell array or one text. '' and NaN are missing: they are null.
if ischar(value), value = cellstr(value); end
if ~iscell(value) && ~isnumeric(value) && ~islogical(value), value = cellstr(value); end
if isnumeric(value) && ~isempty(value)
    text = nirs4all.internal.matrixJSON(value(:).'); text = text(2:end-1);
    return
end
if ~iscell(value), value = num2cell(value); end
texts = cellfun(@item, value(:).', 'UniformOutput', false);
text = ['[' strjoin(texts, ',') ']'];
end

function text = item(value)
if isempty(value), text = 'null'; else, text = nirs4all.internal.toJSON(value, true); end
end
