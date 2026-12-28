function data = augment_samples(data, X, augmentation, selector, count)
%AUGMENT_SAMPLES Append COUNT copies of each selected row with spectra X. See nirs4all.rows.
if nargin < 4, selector = struct(); end
if nargin < 5, count = 1; end
options = struct('selector', selector);
options.augmentation = augmentation; options.count = count;
data = nirs4all.internal.datasetEdit(data, 'augment_samples', options, X);
end
