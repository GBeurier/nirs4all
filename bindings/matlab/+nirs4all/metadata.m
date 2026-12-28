function value = metadata(data, varargin)
%METADATA Selected metadata columns. See nirs4all.rows.
options = nirs4all.internal.selection(varargin);
value = nirs4all.internal.datasetAsk(data, 'metadata', options);
end
