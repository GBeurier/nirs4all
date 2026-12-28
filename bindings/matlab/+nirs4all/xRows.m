function X = xRows(data, sampleIds)
%XROWS Spectra in the given order of sample ids. A copy has its own id.
options.sample = nirs4all.internal.cells(sampleIds);
positions = nirs4all.internal.datasetAsk(data, 'places', options);
blocks = nirs4all.internal.datasetMatrices(data, positions + 1);
X = [blocks{:}];
end
