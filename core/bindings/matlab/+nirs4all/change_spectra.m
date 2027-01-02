function changed = change_spectra(datasets, scenario, varargin)
%CHANGE_SPECTRA The datasets after one change of their spectra, as in nirs4all.robustness.
%   DATASETS is one dataset or a cell array. The option sources names the sources to change. CHANGED is a cell array of
%   datasets, as nirs4all.dataset makes them.
%
%   Example:
%     noisy = nirs4all.change_spectra(struct('X', X, 'y', y), struct('kind', 'spectral_noise', 'severity', 0.01));
%     found = nirs4all.predict(result, noisy{1});
o = nirs4all.internal.options(struct('sources', {{}}), varargin); if ~iscell(datasets), datasets = {datasets}; end
kept = nirs4all.internal.Folder(); flags = struct('methods_library', nirs4all.internal.library(), 'output_data', kept.at('made')); texts = cell(1, numel(datasets)); operands = texts;
for k = 1:numel(datasets), [texts{k}, flags, operands{k}] = nirs4all.internal.sent(datasets{k}, flags); end
answer = nirs4all.internal.call('change_spectra', flags, nirs4all.internal.object('datasets', ['[' strjoin(texts, ',') ']'], ...
    'scenario', nirs4all.internal.toJSON(scenario), 'sources', nirs4all.internal.optional(o.sources, @nirs4all.internal.list)));
files = nirs4all.internal.cells(answer.datasets); changed = cell(1, numel(files));
for k = 1:numel(files)
    own = nirs4all.internal.Folder(); movefile(files{k}, own.at('data')); changed{k} = nirs4all.internal.Dataset(operands{k}, own, {});
end
end
