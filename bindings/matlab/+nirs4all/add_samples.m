function data = add_samples(data, X, indexes)
%ADD_SAMPLES Append spectra with optional indexes.partition and indexes.sample.
if nargin < 3, indexes = struct(); end
values = indexes;
if isfield(indexes, 'sample'), values.sample = jsondecode(nirs4all.internal.nameList(indexes.sample, 'sample')); end
data = nirs4all.internal.datasetEdit(data, 'add_samples', values, X);
end
