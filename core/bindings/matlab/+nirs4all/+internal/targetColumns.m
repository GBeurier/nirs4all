function [names, columns] = targetColumns(word, values, targets, width)
%TARGETCOLUMNS The columns of predicted or of measured values, one for each target, and their names in a frame.
%   VALUES is a matrix, texts, or a struct, a containers.Map or a table with one column for each target. TARGETS names the columns of
%   the others. WIDTH is the number of targets, when it is known.
if isa(values, 'table'), values = table2struct(values, 'ToScalar', true); end
if isa(values, 'containers.Map'), targets = values.keys(); columns = values.values();
elseif isstruct(values), targets = fieldnames(values).'; columns = struct2cell(values).';
else
    if ischar(values) || isstring(values), values = cellstr(values); end
    if isrow(values) && numel(targets) < 2 && (nargin < 4 || width == 1), values = values(:); end
    columns = num2cell(values, 1);
end
columns = cellfun(@(one) one(:), columns, 'UniformOutput', false); names = repmat({word}, size(columns));
if ischar(targets), targets = {targets}; end
if ~isempty(targets)
    if numel(targets) ~= numel(columns), error('nirs4all:Argument', 'targets has %d names for %d columns', numel(targets), numel(columns)); end
    names = strcat(word, '.', targets(:).');
end
end
