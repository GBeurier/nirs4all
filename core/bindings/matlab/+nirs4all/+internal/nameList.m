function [text, ids] = nameList(ids, what, count)
%NAMELIST JSON list of the names of rows or of columns, as text. Whole numbers keep all their digits. COUNT
%   is the number of rows, when it is known.
if isnumeric(ids), ids = num2cell(ids); end
if ischar(ids) || isstring(ids), ids = cellstr(ids); end
if ~iscell(ids), error('nirs4all:Argument', '%s must be text or whole numbers', what); end
for i = 1:numel(ids)
    id = ids{i};
    if ischar(id) || isstring(id), continue; end
    if ~isnumeric(id) || ~isscalar(id) || (isfloat(id) && (~isfinite(id) || id ~= fix(id) || abs(id) >= 2^53))
        error('nirs4all:Argument', '%s need text, integers or whole numbers below 2^53 for doubles', what);
    end
    if isa(id, 'uint64'), ids{i} = sprintf('%u', id); else, ids{i} = sprintf('%d', id); end
end
if nargin > 2 && numel(ids) ~= count, error('nirs4all:Argument', '%s needs one name for each row: %d for %d rows', what, numel(ids), count); end
text = nirs4all.internal.list(ids);
end
