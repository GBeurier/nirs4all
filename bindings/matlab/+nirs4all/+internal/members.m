function pairs = members(value)
%MEMBERS The names and the texts of a dataset in the request of a run.
data = nirs4all.internal.asDataset(value);
pairs = {'dataset', data.record, 'folds', folds(data.folds), 'operands', nirs4all.internal.optional(data.operands), ...
    'aggregate', nirs4all.internal.optional(data.aggregate), 'repetition', nirs4all.internal.optional(data.repetition, @jsonencode)};
end

% One name stays a list.
function text = folds(value)
texts = cellfun(@(fold) nirs4all.internal.object('fold_id', jsonencode(fold.fold_id), 'train_sample_ids', nirs4all.internal.list(fold.train_sample_ids), ...
    'validation_sample_ids', nirs4all.internal.list(fold.validation_sample_ids)), nirs4all.internal.cells(value), 'UniformOutput', false);
text = ''; if ~isempty(texts), text = ['[' strjoin(texts, ',') ']']; end
end
