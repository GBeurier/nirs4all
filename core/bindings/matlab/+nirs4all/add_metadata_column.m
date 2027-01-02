function data = add_metadata_column(data, column, values)
%ADD_METADATA_COLUMN Add a column to the metadata table.
data = nirs4all.internal.asDataset(data); data = data.edit('add_metadata_column', {'column', jsonencode(column)}, {'values', values});
end
