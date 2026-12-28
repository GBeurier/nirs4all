function data = addSamples(data, X, varargin)
%ADDSAMPLES Append spectra with optional 'partition', 'sampleIds', 'wavelengths', 'unit' or 'featureNames'.
options = nirs4all.internal.options(struct('partition', 'train', 'sampleIds', [], 'wavelengths', [], 'unit', 'nm', 'featureNames', {{}}), varargin);
values.partition = options.partition;
if ~isempty(options.sampleIds), values.sample = jsondecode(nirs4all.internal.nameList(options.sampleIds, 'sampleIds')); end
data = nirs4all.internal.datasetEdit(data, 'add_samples', values, X, options);
end
