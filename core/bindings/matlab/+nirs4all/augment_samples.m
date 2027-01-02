function data = augment_samples(data, X, augmentation, selector, count)
%AUGMENT_SAMPLES Append COUNT copies of each selected row with spectra X. See nirs4all.rows.
if nargin < 4, selector = struct(); end
if nargin < 5, count = 1; end
[fields, lists] = nirs4all.internal.selection(selector); fields = [fields {'augmentation', jsonencode(augmentation)}];
if isscalar(count), fields = [fields {'count', nirs4all.internal.toJSON(count)}]; else, lists = [lists {'count', count}]; end
data = nirs4all.internal.asDataset(data); data = data.edit('augment_samples', fields, lists, X);
end
