function data = update_metadata(data, column, values, selector, include_augmented)
%UPDATE_METADATA Change a column on selected rows. See nirs4all.rows.
if nargin < 4, selector = struct(); end
if nargin < 5, include_augmented = true; end
data = nirs4all.internal.asDataset(data); [fields, lists] = nirs4all.internal.selection(selector, include_augmented);
data = data.edit('update_metadata', [fields {'column', jsonencode(column)}], [lists {'values', values}]);
end
