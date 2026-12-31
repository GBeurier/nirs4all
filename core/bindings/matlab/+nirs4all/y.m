function value = y(data, selector, include_augmented)
%Y Selected targets. Use the pair 'y', 'raw' for labels. See nirs4all.rows.
if nargin < 2, selector = struct(); end
if nargin < 3, include_augmented = true; end
options = struct('selector', selector, 'include_augmented', include_augmented);
value = nirs4all.internal.datasetAsk(data, 'y', options);
end
