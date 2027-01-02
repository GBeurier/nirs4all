function X = x_rows(data, sample_ids)
%X_ROWS Spectra in the given order of sample ids. A copy has its own id.
[~, ids] = nirs4all.internal.nameList(sample_ids, 'sample_ids');
data = nirs4all.internal.asDataset(data); [~, columns] = data.ask('dataset_places', {}, {'sample', ids});
blocks = data.spectra(columns{1} + 1); X = [blocks{:}];
end
