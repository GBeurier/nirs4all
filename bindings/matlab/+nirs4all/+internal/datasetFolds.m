% One name stays a list.
function text = datasetFolds(value)
texts = cellfun(@(fold) nirs4all.internal.object('fold_id', nirs4all.internal.optional(fold.fold_id, @jsonencode), 'train_sample_ids', nirs4all.internal.list(fold.train_sample_ids), ...
    'validation_sample_ids', nirs4all.internal.list(fold.validation_sample_ids)), nirs4all.internal.cells(value), 'UniformOutput', false);
text = ''; if ~isempty(texts), text = ['[' strjoin(texts, ',') ']']; end
end
