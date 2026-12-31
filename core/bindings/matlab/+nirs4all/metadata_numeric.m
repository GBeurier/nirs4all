function value = metadata_numeric(data, column, selector, method, include_augmented)
%METADATA_NUMERIC Read a column as label or onehot values and their classes.
if nargin < 3, selector = struct(); end
if nargin < 4, method = 'label'; end
if nargin < 5, include_augmented = true; end
options = struct('selector', selector, 'include_augmented', include_augmented);
options.column = column; options.method = method;
value = nirs4all.internal.datasetAsk(data, 'metadata_numeric', options);
end
