function [report, nativeJson] = robustnessReport(data, reference, scenarios, varargin)
%ROBUSTNESSREPORT Robustness report of a model outside a recipe, from its predictions.
%   REFERENCE is a struct with points and, with a calibration, calibration: structs with
%   sample_ids, values (samples by targets or classes) and, for probabilities, classes.
%   SCENARIOS is a cell array of the same structs with the scenario that changeSpectra applied.
%   'mode', 'partition', 'sliceBy', 'calibration' and 'trainingIds' are those of
%   pipelineRobustness.
p = inputParser(); addParameter(p, 'mode', 'clean_frozen'); addParameter(p, 'partition', '');
addParameter(p, 'sliceBy', {}); addParameter(p, 'calibration', []); addParameter(p, 'trainingIds', {});
addParameter(p, 'methodsLibrary', ''); addParameter(p, 'cli', ''); parse(p, varargin{:});
cases = cellfun(@caseJSON, scenarios, 'UniformOutput', false);
[names, texts] = nirs4all.auditJSON(p.Results); members = [names; texts];
record = nirs4all.requestJSON('dataset', nirs4all.datasetJSON(data), 'reference', caseJSON(reference), ...
    'scenarios', ['[' strjoin(cases(:).', ',') ']'], members{:});
[report, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'robustness-predictions', record, ...
    struct('methods_library', nirs4all.methodsLibrary(p.Results.methodsLibrary)));
nirs4all.showWarnings(report);
end

function text = caseJSON(item)
if ischar(item), text = item; return; end
texts = {'', '', ''}; names = {'scenario', 'points', 'calibration'};
if isfield(item, 'scenario'), texts{1} = nirs4all.nativeObjectJSON(item.scenario); end
for k = 2:3
    if ~isfield(item, names{k}), continue; end
    points = item.(names{k}); classes = '';
    if isfield(points, 'classes'), classes = nirs4all.listJSON(points.classes); end
    texts{k} = nirs4all.requestJSON('sample_ids', nirs4all.sampleIdsJSON(points.sample_ids), ...
        'values', nirs4all.matrixJSON(points.values), 'classes', classes);
end
members = [names; texts]; text = nirs4all.requestJSON(members{:});
end
