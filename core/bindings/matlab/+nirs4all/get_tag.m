function value = get_tag(data, name, selector)
%GET_TAG Read a tag on selected rows. See nirs4all.rows.
if nargin < 3, selector = struct(); end
data = nirs4all.internal.asDataset(data); [fields, lists] = nirs4all.internal.selection(selector);
[names, columns] = data.ask('get_tag', [fields {'name', jsonencode(name)}], lists); value = columns{strcmp(names, 'values')};
end
