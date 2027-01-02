function text = datasetFolds(folds)
%DATASETFOLDS The JSON of folds, or '' for none. A fold can have metadata, as struct('repetition', 1).
part = @(fold, name, write) optionalPart(fold, name, write); list = @(ids) nirs4all.internal.nameList(ids, 'The rows of a fold');
texts = cellfun(@(fold) nirs4all.internal.object('fold_id', part(fold, 'fold_id', @jsonencode), 'train_sample_ids', list(fold.train_sample_ids), ...
    'validation_sample_ids', list(fold.validation_sample_ids), 'metadata', part(fold, 'metadata', @nirs4all.internal.toJSON)), nirs4all.internal.cells(folds), 'UniformOutput', false);
text = ''; if ~isempty(texts), text = ['[' strjoin(texts, ',') ']']; end
end

function text = optionalPart(fold, name, write)
text = ''; if isfield(fold, name) && ~isempty(fold.(name)), text = write(fold.(name)); end
end
