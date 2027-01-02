function data = add_metadata(data, metadata)
%ADD_METADATA Append metadata rows, with one field for each column.
data = nirs4all.internal.asDataset(data); [names, values] = nirs4all.internal.named(metadata, 'metadata');
data = data.edit('add_metadata', {}, nirs4all.internal.prefixed('metadata', names, values));
end
