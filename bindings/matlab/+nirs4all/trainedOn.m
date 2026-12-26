function same = trainedOn(model, dataset)
%TRAINEDON Whether a run trained on DATASET: the same samples, names, values and partitions.
record = nirs4all.requestJSON('model', model.nativeJson, 'dataset', nirs4all.datasetJSON(dataset));
answer = nirs4all.workflowCli(model.coreCli, 'pipeline-trained-on', record, struct());
same = answer.trained_on;
end
