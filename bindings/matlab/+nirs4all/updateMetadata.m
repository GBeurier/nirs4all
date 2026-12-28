function data = updateMetadata(data, column, values, varargin)
%UPDATEMETADATA Change a column on selected rows. See nirs4all.rows.
options = nirs4all.internal.selection(varargin);
options.column = column; options.values = nirs4all.internal.cells(values);
data = nirs4all.internal.datasetEdit(data, 'update_metadata', options);
end
