% The cells of each target. Numbers are measured values; text and logical values are classes. A row is one
% target, or the targets of the one sample of X.
function [text, names, task] = datasetTargets(y, count, o)
text = ''; names = ''; task = nirs4all.internal.optional(o.task_type, @jsonencode);
if ~isempty(o.target_names), names = nirs4all.internal.list(o.target_names); end
if isempty(y), return; end
if isstruct(y) && isscalar(y)
    if isempty(names), names = nirs4all.internal.list(fieldnames(y)); end
    columns = struct2cell(y).';
else
    if ischar(y) || isstring(y), y = cellstr(y); end
    if isrow(y) && count ~= 1, y = y(:); end
    columns = arrayfun(@(k) y(:, k), 1:size(y, 2), 'UniformOutput', false);
end
if isempty(task) && any(cellfun(@(column) iscell(column) || ischar(column) || islogical(column), columns)), task = '"classification"'; end
columns = cellfun(@cells_, columns, 'UniformOutput', false); text = ['[' strjoin(columns, ',') ']'];
end

% A measured value has an exponent, so that no reader takes a large one for an exact integer.
function text = cells_(column)
if islogical(column), names = {'false', 'true'}; column = names(column + 1); end
if ~isfloat(column), text = nirs4all.internal.list(column); return; end
if ~isreal(column) || any(isinf(column(:))), error('nirs4all:Argument', 'y has an infinite value: write NaN for one that is not measured'); end
text = ['[' strrep(strjoin(arrayfun(@(value) sprintf('%.16e', value), column(:).', 'UniformOutput', false), ','), 'NaN', 'null') ']'];
end
