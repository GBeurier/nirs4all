function [names, lists] = datasetTargets(y, count, target_names)
%DATASETTARGETS The names of the targets as JSON, where [] says that nobody named them, and pairs of a list and its cells.
%   A row is one target, or the targets of the one sample of X: COUNT is the number of samples.
names = ''; lists = {}; if ~isempty(target_names), names = nirs4all.internal.list(target_names); end
if isempty(y), return; end
if isa(y, 'table') || isstruct(y) && isscalar(y) || isa(y, 'containers.Map')
    [own, columns] = nirs4all.internal.named(y, 'y'); if isempty(names), names = nirs4all.internal.list(own); end
else
    if ischar(y), y = cellstr(y); end
    if isrow(y) && count ~= 1, y = y(:); end
    columns = arrayfun(@(k) y(:, k), 1:size(y, 2), 'UniformOutput', false); if isempty(names), names = '[]'; end
end
lists = nirs4all.internal.prefixed('target', arrayfun(@(k) sprintf('%d', k), 0:numel(columns) - 1, 'UniformOutput', false), columns);
end
