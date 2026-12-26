function same = trainedOn(object, data)
%TRAINEDON Whether a run trained on this dataset: the same samples, names, values and partitions.
model = nirs4all.internal.asModel(object);
answer = nirs4all.internal.call('pipeline-trained-on', struct(), nirs4all.internal.object('model', model.native_json, 'dataset', nirs4all.internal.datasetText(data)));
same = answer.trained_on;
end
