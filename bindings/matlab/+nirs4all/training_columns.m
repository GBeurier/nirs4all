function columns = training_columns(object, data)
%TRAINING_COLUMNS For each source, the columns of DATA that hold the bands of a training, in its order.
%   OBJECT is the result of nirs4all.run, the path of its .n4a file, or the dataset of a training. A band that is
%   missing is refused.
if nirs4all.internal.isPath(object)
    trained = {'trained', jsonencode(nirs4all.internal.fullPath(object))};
elseif ~(isstruct(object) || ischar(object) || isnumeric(object))
    model = nirs4all.internal.asModel(object); trained = {'model', model.native_json};
else
    trained = {'trained', nirs4all.internal.datasetText(object)};
end
answer = nirs4all.internal.warn(nirs4all.internal.call('training_columns', struct(), nirs4all.internal.object('given', nirs4all.internal.datasetText(data), trained{:})));
columns = answer.columns; if ~iscell(columns), columns = num2cell(columns, 2); end
columns = cellfun(@(places) places(:).' + 1, columns(:).', 'UniformOutput', false);
end
