function [result, nativeJson] = robustness(model, X, y, sampleIds, varargin)
%ROBUSTNESS Audit frozen native observed/Gaussian replay with keyed truth.
p = inputParser(); addParameter(p, 'cli', '');
addParameter(p, 'sourceId', '');
addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH'));
addParameter(p, 'scenarios', {struct('id','observed','kind','observed','severity',0,'seed',0), ...
    struct('id','gaussian','kind','spectral_noise','severity',0.01,'seed',1)});
parse(p, varargin{:}); o = p.Results;
if isempty(o.cli) && isstruct(model) && isfield(model,'cli'), o.cli = model.cli; end
if isempty(o.methodsLibrary), o.methodsLibrary = getenv('N4M_LIB_PATH'); end
if isstruct(model), archive = model.archive; else, archive = model; end
if nargin < 4, sampleIds = {}; end
if isstruct(o.scenarios), o.scenarios = num2cell(o.scenarios); end
record = nirs4all.uncertaintyInput(X, sampleIds, o.sourceId, struct('scenarios',{o.scenarios}), o.cli);
record = [record(1:end-1) ',"truth":' nirs4all.truthJSON(y, sampleIds) '}'];
flags = struct('archive', archive, 'methods_library', o.methodsLibrary, ...
    'run_id', nirs4all.temporaryRunId('run:robustness:'));
[result, nativeJson] = nirs4all.workflowCli(o.cli, 'robustness', record, flags);
end
