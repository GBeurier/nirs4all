function value = y(data, varargin)
%Y Selected targets. Use the pair 'y', 'raw' for labels. See nirs4all.rows.
options = nirs4all.internal.selection(varargin);
value = nirs4all.internal.datasetAsk(data, 'y', options);
end
