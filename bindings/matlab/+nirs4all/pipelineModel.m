function model = pipelineModel(object, row)
%PIPELINEMODEL Final model of the pipeline that a ROW of pipelineResults names.
%   ROW is also the identifier of a run in runIds. Without it, the run of the best model.
text = '';
if nargin > 1 && ischar(row)
    text = nirs4all.requestJSON('run_id', jsonencode(row));
elseif nargin > 1
    names = {'run_id', 'variant_id', 'model_id', 'model_name'};
    names = names(isfield(row, names)); values = cellfun(@(name) jsonencode(row.(name)), names, 'UniformOutput', false);
    members = [names; values];
    text = nirs4all.requestJSON(members{:});
end
record = nirs4all.requestJSON('model', object.nativeJson, 'row', text);
[result, nativeJson, cli] = nirs4all.workflowCli(object.coreCli, 'pipeline-model', record, struct());
model = nirs4all.NativePipeline.fromRecord(result, nativeJson, cli, object.methodsLibrary);
end
