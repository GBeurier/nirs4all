function [names, values] = metadataColumns(metadata, count)
%METADATACOLUMNS The columns of the metadata, a struct or a containers.Map: numbers, logical values or cells of text.
if isempty(metadata), names = {}; values = {}; return; end
if isa(metadata, 'containers.Map')
    names = metadata.keys(); values = metadata.values();
elseif isstruct(metadata) && isscalar(metadata)
    names = fieldnames(metadata).'; values = struct2cell(metadata).';
else
    error('nirs4all:Argument', 'metadata is a struct with one field for each column');
end
for i = 1:numel(values)
    if ischar(values{i}) || isstring(values{i}), values{i} = cellstr(values{i}); end
    if ~(iscell(values{i}) || isnumeric(values{i}) || islogical(values{i})) || numel(values{i}) ~= count
        error('nirs4all:Argument', 'The metadata column %s needs one value for each of the %d rows', names{i}, count);
    end
end
end
