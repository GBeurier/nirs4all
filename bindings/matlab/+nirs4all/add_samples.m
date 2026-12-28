function data = add_samples(data, X, indexes, varargin)
%ADD_SAMPLES Append spectra with optional indexes.partition and indexes.sample.
%   The options wavelengths, unit and feature_names describe the columns of X, as in nirs4all.dataset.
if nargin < 3, indexes = struct(); end
bands = nirs4all.internal.options(struct('wavelengths', [], 'unit', 'nm', 'feature_names', {{}}), varargin);
values = indexes;
if isfield(indexes, 'sample'), values.sample = jsondecode(nirs4all.internal.nameList(indexes.sample, 'sample')); end
data = nirs4all.internal.datasetEdit(data, 'add_samples', values, X, bands);
end
