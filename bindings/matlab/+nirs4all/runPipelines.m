function runs = runPipelines(datasets, recipes, varargin)
%RUNPIPELINES Run each recipe on each dataset, and rank them together.
%   DATASETS is a cell array of structs with 'dataset' and optional 'folds', 'operands',
%   'aggregate' and 'refit_scope'. RECIPES is a cell array of recipes. 'nJobs', 'checkpoint',
%   'workspace' and 'sourceId' are those of runPipeline. 'resultsPath' names a folder that gets
%   one experiment for each run. RUNS has runIds, failed (the recipes whose operator failed,
%   with places from 0) and warnings. pipelineResults reads its rows.
p = inputParser(); addParameter(p, 'sourceId', ''); addParameter(p, 'nJobs', []);
addParameter(p, 'checkpoint', ''); addParameter(p, 'workspace', ''); addParameter(p, 'resultsPath', '');
addParameter(p, 'cli', ''); addParameter(p, 'methodsLibrary', '');
parse(p, varargin{:}); options = p.Results;
library = nirs4all.methodsLibrary(options.methodsLibrary);
items = cellfun(@itemJSON, datasets, 'UniformOutput', false);
texts = cellfun(@nirs4all.nativeRecipeJSON, recipes, 'UniformOutput', false);
record = nirs4all.requestJSON('datasets', ['[' strjoin(items(:).', ',') ']'], ...
    'pipelines', ['[' strjoin(texts(:).', ',') ']'], 'n_jobs', given(options.nJobs), ...
    'checkpoint', given(options.checkpoint), 'workspace', given(options.workspace), ...
    'results_path', given(options.resultsPath));
flags = struct('source_id', options.sourceId, 'methods_library', library, ...
    'run_id', nirs4all.temporaryRunId('run:matlab:pipelines:'));
[answer, nativeJson, cli] = nirs4all.workflowCli(options.cli, 'pipeline-run', record, flags);
runs = struct('nativeJson', nativeJson, 'coreCli', cli, 'methodsLibrary', library);
runs.runIds = cellfun(@(run) run.results.manifest.run_id, nirs4all.asCells(answer.runs), 'UniformOutput', false);
runs.failed = answer.failed;
runs.warnings = cellstr(answer.warnings);
end

function text = given(value)
text = ''; if ~isempty(value), text = jsonencode(value); end
end

function text = itemJSON(item)
known = {'dataset', 'folds', 'operands', 'aggregate', 'refit_scope'};
if ~isstruct(item) || ~isfield(item, 'dataset') || ~all(ismember(fieldnames(item), known))
    error('nirs4all:Pipeline', 'Each item of datasets has dataset, and optional folds, operands, aggregate and refit_scope');
end
texts = {nirs4all.datasetJSON(item.dataset), '', '', '', ''};
for k = 2:numel(known)
    if ~isfield(item, known{k}), continue; end
    value = item.(known{k});
    if k == 2 && isstruct(value), value = num2cell(value); end   % one fold is still a list
    texts{k} = nirs4all.nativeObjectJSON(value);
end
members = [known; texts];
text = nirs4all.requestJSON(members{:});
end
