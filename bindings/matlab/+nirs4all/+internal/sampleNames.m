function names = sampleNames(ids, count, what)
%SAMPLENAMES The names of rows as a cell array of text. Whole numbers keep all their digits.
if isnumeric(ids)
    if isfloat(ids) && any(~isfinite(ids(:)) | ids(:) ~= fix(ids(:)) | abs(ids(:)) >= 2^53)
        error('nirs4all:Argument', '%s must be text or whole numbers below 2^53', what);
    end
    ids = arrayfun(@(id) sprintf('%d', id), ids(:).', 'UniformOutput', false);
end
if ~(ischar(ids) || iscellstr(ids) || isstring(ids)) %#ok<ISCLSTR>
    error('nirs4all:Argument', '%s must be text or whole numbers', what);
end
names = reshape(cellstr(ids), 1, []);
if numel(names) ~= count, error('nirs4all:Argument', '%s has %d names for %d rows', what, numel(names), count); end
if any(cellfun(@(name) isempty(strtrim(name)), names)), error('nirs4all:Argument', '%s has a row without a name', what); end
end
