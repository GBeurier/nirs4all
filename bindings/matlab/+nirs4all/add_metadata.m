function data = add_metadata(data, metadata)
%ADD_METADATA Append metadata rows, with one field for each column.
options.columns = structfun(@nirs4all.internal.cells, metadata, 'UniformOutput', false);
data = nirs4all.internal.datasetEdit(data, 'add_metadata', options);
end
