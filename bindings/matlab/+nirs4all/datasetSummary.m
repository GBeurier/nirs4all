function value = datasetSummary(data)
%DATASETSUMMARY Counts, sources, task, classes and effective settings.
options = struct();
value = nirs4all.internal.datasetAsk(data, 'summary', options);
end
