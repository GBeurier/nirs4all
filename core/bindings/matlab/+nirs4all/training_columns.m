function columns = training_columns(object, data)
%TRAINING_COLUMNS For each source, the columns of DATA that hold the bands of a training, in its order.
%   OBJECT is the result of nirs4all.run, one of its models, the path of its .n4a file, or the dataset of a training. A band that is
%   missing is refused.
options = struct(); trained = ''; objects = {'nirs4all.internal.Results', 'nirs4all.internal.Model', 'nirs4all.internal.Session'};
if any(cellfun(@(kind) isa(object, kind), objects)) || nirs4all.internal.isPath(object) && strcmpi(object(max(1, end - 3):end), '.n4a')
    model = nirs4all.internal.asModel(object); [options, kept] = model.place(); %#ok<ASGLU>
else, [trained, options] = nirs4all.internal.sent(object, options); end
[given, options] = nirs4all.internal.sent(data, options);
answer = nirs4all.internal.warn(nirs4all.internal.call('training_columns', options, nirs4all.internal.object('given', given, 'trained', trained)));
columns = answer.columns; if ~iscell(columns), columns = num2cell(columns, 2); end
columns = cellfun(@(places) places(:).' + 1, columns(:).', 'UniformOutput', false);
end
