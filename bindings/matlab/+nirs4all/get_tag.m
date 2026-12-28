function value = get_tag(data, name, selector)
%GET_TAG Read a tag on selected rows. See nirs4all.rows.
if nargin < 3, selector = struct(); end
options = struct('selector', selector);
options.name = name;
value = nirs4all.internal.datasetAsk(data, 'get_tag', options);
end
