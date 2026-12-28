function X = x_rows(data, sample_ids)
%X_ROWS Spectra in the given order of sample ids. A copy has its own id.
options.sample = nirs4all.internal.cells(sample_ids);
positions = nirs4all.internal.datasetAsk(data, 'dataset_places', options);
blocks = nirs4all.internal.datasetMatrices(data, positions + 1);
X = [blocks{:}];
end
