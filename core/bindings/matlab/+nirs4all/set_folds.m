function data = set_folds(data, folds)
%SET_FOLDS Set the training and validation ids of each fold as in nirs4all.dataset.
options.folds = nirs4all.internal.cells(jsondecode(nirs4all.internal.datasetFolds(folds)));
data = nirs4all.internal.datasetEdit(data, 'set_folds', options);
end
