function [text, names] = metadataText(metadata)
%METADATATEXT JSON of the metadata, a struct or a containers.Map: numbers, logical values or cells of text.
if isa(metadata, 'containers.Map')
    names = metadata.keys(); values = metadata.values();
elseif isstruct(metadata) && isscalar(metadata)
    names = fieldnames(metadata).'; values = struct2cell(metadata).';
else
    error('nirs4all:Argument', 'metadata is a struct with one field for each column');
end
pairs = [names; cellfun(@nirs4all.internal.list, values, 'UniformOutput', false)]; text = nirs4all.internal.object(pairs{:});
end
