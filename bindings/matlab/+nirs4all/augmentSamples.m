function data = augmentSamples(data, X, augmentation, count, varargin)
%AUGMENTSAMPLES Append COUNT copies of each selected row with spectra X. See nirs4all.rows.
if nargin < 4, count = 1; end
options = nirs4all.internal.selection(varargin);
options.augmentation = augmentation; options.count = count;
data = nirs4all.internal.datasetEdit(data, 'augment_samples', options, X);
end
