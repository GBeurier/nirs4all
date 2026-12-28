function data = add_metadata_column(data, column, values)
%ADD_METADATA_COLUMN Add a column to the metadata table.
options.column = column; options.values = nirs4all.internal.cells(values, NaN);
data = nirs4all.internal.datasetEdit(data, 'add_metadata_column', options);
end
