function value = metadataNumeric(data, column, method, varargin)
%METADATANUMERIC Read a column as label or onehot values and their classes.
options = nirs4all.internal.selection(varargin);
options.column = column; if nargin > 2, options.method = method; end
value = nirs4all.internal.datasetAsk(data, 'metadata_numeric', options);
end
