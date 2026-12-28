function data = addMetadataColumn(data, column, values)
%ADDMETADATACOLUMN Add a column to the metadata table.
options.column = column; options.values = nirs4all.internal.cells(values);
data = nirs4all.internal.datasetEdit(data, 'add_metadata_column', options);
end
