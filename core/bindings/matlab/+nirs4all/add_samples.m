function data = add_samples(data, X, indexes, varargin)
%ADD_SAMPLES Append spectra with optional indexes.partition and indexes.sample.
%   The options wavelengths, unit and feature_names describe the columns of X, as in nirs4all.dataset.
if nargin < 3, indexes = struct(); end
bands = nirs4all.internal.options(struct('wavelengths', [], 'unit', '', 'feature_names', {{}}), varargin); some = @nirs4all.internal.optional;
fields = {'wavelengths', some(bands.wavelengths, @nirs4all.internal.list), 'unit', some(bands.unit), 'feature_names', some(bands.feature_names, @nirs4all.internal.list)}; lists = {};
if isfield(indexes, 'sample'), [~, ids] = nirs4all.internal.nameList(indexes.sample, 'sample'); lists = {'sample', ids}; indexes = rmfield(indexes, 'sample'); end
for name = reshape(fieldnames(indexes), 1, [])
    value = indexes.(name{1});
    if nirs4all.internal.isPath(value), fields = [fields {name{1}, jsonencode(value)}]; else, lists = [lists {name{1}, value}]; end %#ok<AGROW>
end
data = nirs4all.internal.asDataset(data); data = data.edit('add_samples', fields, lists, X);
end
