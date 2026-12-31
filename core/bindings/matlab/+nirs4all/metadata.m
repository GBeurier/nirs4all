function value = metadata(data, selector, include_augmented)
%METADATA Selected metadata columns. See nirs4all.rows.
if nargin < 2, selector = struct(); end
if nargin < 3, include_augmented = true; end
options = struct('selector', selector, 'include_augmented', include_augmented);
value = nirs4all.internal.datasetAsk(data, 'metadata', options);
end
