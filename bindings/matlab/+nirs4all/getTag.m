function value = getTag(data, name, varargin)
%GETTAG Read a tag on selected rows. See nirs4all.rows.
options = nirs4all.internal.selection(varargin);
options.name = name;
value = nirs4all.internal.datasetAsk(data, 'get_tag', options);
end
