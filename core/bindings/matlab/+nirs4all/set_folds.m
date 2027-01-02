function data = set_folds(data, folds)
%SET_FOLDS Set the training and validation ids of each fold as in nirs4all.dataset.
data = nirs4all.internal.asDataset(data); folds = nirs4all.internal.cells(folds); ids = cell(1, numel(folds)); turns = zeros(1, numel(folds)); lists = {};
for k = 1:numel(folds)
    fold = folds{k}; if isfield(fold, 'fold_id'), ids{k} = fold.fold_id; end
    if isfield(fold, 'metadata') && isfield(fold.metadata, 'repetition'), turns(k) = fold.metadata.repetition; end
    for part = {'train', 'validation'}
        [~, rows] = nirs4all.internal.nameList(fold.([part{1} '_sample_ids']), 'The rows of a fold'); lists = [lists {sprintf('fold.%d.%s', k - 1, part{1}), rows}]; %#ok<AGROW>
    end
end
fields = {'folds', nirs4all.internal.list(ids)}; if any(turns), fields = [fields {'fold_repetitions', nirs4all.internal.list(turns)}]; end
data = data.edit('set_folds', fields, lists);
end
