function datasets = changeSpectra(datasets, scenario, varargin)
%CHANGESPECTRA Datasets after one change of their spectra, for a model outside a recipe.
%   DATASETS is a cell array: give together the datasets of one scenario, and each row has its
%   own draw. The result is a cell array of JSON texts, which the other functions read and
%   which jsondecode shows. SCENARIO is one of those of pipelineRobustness.
p = inputParser(); addParameter(p, 'sources', {}); addParameter(p, 'methodsLibrary', '');
addParameter(p, 'cli', ''); parse(p, varargin{:});
texts = cellfun(@nirs4all.datasetJSON, datasets, 'UniformOutput', false);
record = nirs4all.requestJSON('datasets', ['[' strjoin(texts(:).', ',') ']'], ...
    'scenario', nirs4all.nativeObjectJSON(scenario), 'sources', nirs4all.listJSON(p.Results.sources), 'as_text', 'true');
answer = nirs4all.workflowCli(p.Results.cli, 'robustness-datasets', record, ...
    struct('methods_library', nirs4all.methodsLibrary(p.Results.methodsLibrary)));
datasets = cellstr(answer.datasets);
end
