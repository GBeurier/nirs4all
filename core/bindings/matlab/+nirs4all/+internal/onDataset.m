function answer = onDataset(command, model, data, selector, pairs, destination, given)
%ONDATASET Ask Core about a model, or about a function that predicts, on a dataset with targets. GIVEN has the files of
%   the datasets that PAIRS name.
callback = ''; answers = {}; flags = nirs4all.internal.flags('audit'); [text, given] = nirs4all.internal.sent(data, given);
if isa(model, 'function_handle')
    if ~isempty(destination), error('nirs4all:Argument', 'archive needs a model that nirs4all can write, and not a function'); end
    callback = '0';
else, [flags, kept] = nirs4all.internal.modelFlags(model, 'audit'); end %#ok<ASGLU>
flags.destination = nirs4all.internal.fullPath(destination); flags.data = given.data;
pairs = [{'dataset', text, 'selector', nirs4all.internal.optional(selector, @nirs4all.internal.toJSON)} pairs];
while true
    answer = nirs4all.internal.call(command, flags, nirs4all.internal.object(pairs{:}, 'callback', callback));
    if ~isfield(answer, 'predict'), break; end
    for batch = nirs4all.internal.cells(answer.predict)
        answers{end+1} = points(model, batch{1}); %#ok<AGROW>
    end
    if isfield(answer, 'next'), callback = jsonencode(answer.next);
    else, callback = ['[' strjoin(answers, ',') ']']; end
end
answer = nirs4all.internal.warn(answer);
end

function text = points(model, rows)
info = struct('sample_ids', {rows.sample_ids}, 'numbered_rows', rows.numbered_rows, 'groups', {rows.groups}, 'metadata', rows.metadata);
if nargin(model) == 1, values = model(rows.x); else, values = model(rows.x, info); end
classes = '';
if isstruct(values) && isfield(values, 'values')
    if isfield(values, 'sample_ids'), rows.sample_ids = values.sample_ids; end
    if isfield(values, 'classes'), classes = nirs4all.internal.list(values.classes); end
    values = values.values;
end
[values, names] = nirs4all.internal.tableColumns(values);
if isrow(values) && numel(rows.sample_ids) > 1, values = values(:); end
text = nirs4all.internal.object('sample_ids', nirs4all.internal.list(rows.sample_ids), 'values', nirs4all.internal.matrixJSON(values), 'classes', classes, 'prediction_names', names);
end
