function changed = changeSpectra(datasets, scenario, varargin)
%CHANGESPECTRA The datasets after one change of their spectra, as in nirs4all.robustness.
%   DATASETS is a cell array. The option sources names the sources to change. CHANGED is a cell array of
%   records of IO as JSON text, for nirs4all.predict.
o = nirs4all.internal.options(struct('sources', {{}}), varargin); if ~iscell(datasets), datasets = {datasets}; end
texts = cellfun(@nirs4all.internal.datasetText, datasets(:).', 'UniformOutput', false);
[~, text] = nirs4all.internal.call('robustness-datasets', struct('methods_library', nirs4all.internal.library()), nirs4all.internal.object('datasets', ['[' strjoin(texts, ',') ']'], ...
    'scenario', nirs4all.internal.toJSON(scenario), 'sources', nirs4all.internal.optional(o.sources, @nirs4all.internal.list)));
changed = nirs4all.internal.parts(nirs4all.internal.member(text, 'datasets'));
end
