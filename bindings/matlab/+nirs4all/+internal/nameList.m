function text = nameList(ids, what, count)
%NAMELIST JSON list of the names of rows or of columns, as text. Whole numbers keep all their digits. COUNT
%   is the number of rows, when it is known.
if isnumeric(ids)
    if isfloat(ids) && any(~isfinite(ids(:)) | ids(:) ~= fix(ids(:)) | abs(ids(:)) >= 2^53)
        error('nirs4all:Argument', '%s must be text or whole numbers below 2^53', what);
    end
    ids = arrayfun(@(id) sprintf('%d', id), ids(:).', 'UniformOutput', false);
end
if ~(ischar(ids) || iscellstr(ids) || isstring(ids)) %#ok<ISCLSTR>
    error('nirs4all:Argument', '%s must be text or whole numbers', what);
end
ids = reshape(cellstr(ids), 1, []);
if nargin > 2 && numel(ids) ~= count, error('nirs4all:Argument', '%s needs one name for each row: %d for %d rows', what, numel(ids), count); end
text = nirs4all.internal.list(ids);
end
