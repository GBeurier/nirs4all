function same = trained_on(object, data)
%TRAINED_ON Whether a run trained on this dataset: the same samples, names, values and partitions.
model = nirs4all.internal.asModel(object); [options, kept] = model.place(); %#ok<ASGLU>
answer = nirs4all.internal.call('trained_on', options, nirs4all.internal.object('dataset', nirs4all.internal.datasetText(data)));
same = answer.trained_on;
end
