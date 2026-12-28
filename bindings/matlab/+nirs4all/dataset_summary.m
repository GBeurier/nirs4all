function value = dataset_summary(data)
%DATASET_SUMMARY Counts, sources, task, classes and effective settings.
options = struct();
value = nirs4all.internal.datasetAsk(data, 'dataset_summary', options);
end
