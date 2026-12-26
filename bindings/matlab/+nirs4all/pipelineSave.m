function result = pipelineSave(model, directory)
%PIPELINESAVE Save the results and the model of a run as an experiment, which a workspace imports.
result = nirs4all.workflowCli(model.coreCli, 'pipeline-save', model.nativeJson, struct('destination', directory));
end
