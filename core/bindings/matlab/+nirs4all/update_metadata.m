function data = update_metadata(data, column, values, selector, include_augmented)
%UPDATE_METADATA Change a column on selected rows. See nirs4all.rows.
if nargin < 4, selector = struct(); end
if nargin < 5, include_augmented = true; end
options = struct('selector', selector, 'include_augmented', include_augmented);
options.column = column; options.values = nirs4all.internal.cells(values, NaN);
data = nirs4all.internal.datasetEdit(data, 'update_metadata', options);
end
