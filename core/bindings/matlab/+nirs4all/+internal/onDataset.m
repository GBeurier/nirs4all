function answer = onDataset(command, model, data, selector, pairs, destination)
%ONDATASET Ask Core about the model of a run, or about its .n4a file, on a dataset with targets.
stored = nirs4all.internal.isPath(model); known = '';
if ~isempty(destination) && ~stored
    error('nirs4all:Argument', 'Write the model to a .n4a file with nirs4all.export, and give this file as the model');
end
flags = nirs4all.internal.ask('audit'); flags.destination = nirs4all.internal.fullPath(destination);
callback = ''; answers = {};
if isa(model, 'function_handle')
    callback = '0';
elseif stored
    flags.archive = nirs4all.internal.fullPath(model);
else
    model = nirs4all.internal.asModel(model); known = model.native_json;
    if strcmp(model.kind, 'fit')
        [flags.archive, cleanup] = nirs4all.internal.temporary(model.archive); %#ok<ASGLU>
    elseif ~any(strcmp(model.kind, {'run', 'runs'}))
        error('nirs4all:Argument', 'This needs the model of a run');
    end
end
pairs = [{'model', known, 'dataset', nirs4all.internal.datasetText(data), ...
    'selector', nirs4all.internal.optional(selector, @nirs4all.internal.toJSON)} pairs];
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
