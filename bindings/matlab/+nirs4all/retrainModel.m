function model = retrainModel(source, dataset, mode, newModel, varargin)
%RETRAINMODEL Ask Core for the FittedModel that a new training of a run or of a FittedModel gives.
%   Use transfer, or the retrain of the model.
p = inputParser(); addParameter(p, 'methodsLibrary', source.methodsLibrary); parse(p, varargin{:});
library = nirs4all.methodsLibrary(p.Results.methodsLibrary);
folder = tempname(); mkdir(folder); cleanup = onCleanup(@() rmdir(folder, 's')); %#ok<NASGU>
made = fullfile(folder, 'model.n4a'); known = ''; new = '';
flags = struct('destination', made, 'methods_library', library, 'run_id', nirs4all.temporaryRunId('run:matlab:retrain:'));
if isa(source, 'nirs4all.FittedModel')
    flags.archive = source.export(fullfile(folder, 'source.n4a'));
else
    known = source.nativeJson;
end
if ~isempty(newModel), new = nirs4all.nativeObjectJSON(newModel); end
record = nirs4all.requestJSON('mode', jsonencode(mode), 'model', known, ...
    'dataset', nirs4all.datasetJSON(dataset), 'new_model', new);
nirs4all.workflowCli(source.coreCli, 'model-retrain', record, flags);
model = nirs4all.FittedModel(made, source.coreCli, library);
end
