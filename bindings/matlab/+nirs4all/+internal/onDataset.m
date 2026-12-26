function answer = onDataset(command, model, data, partition, pairs, destination)
%ONDATASET Ask Core about the model of a run, or about its .n4a file, on a dataset with targets.
stored = nirs4all.internal.isPath(model); known = '';
if ~isempty(destination) && ~stored
    error('nirs4all:Argument', 'Write the model to a .n4a file with nirs4all.export, and give this file as the model');
end
flags = nirs4all.internal.ask('audit'); flags.destination = nirs4all.internal.fullPath(destination);
if stored
    flags.archive = nirs4all.internal.fullPath(model);
else
    model = nirs4all.internal.asModel(model); known = model.native_json;
    if ~strcmp(model.kind, 'run'), error('nirs4all:Argument', 'This needs the model of a run'); end
end
answer = nirs4all.internal.warn(nirs4all.internal.call(command, flags, nirs4all.internal.object('model', known, 'dataset', nirs4all.internal.datasetText(data), ...
    'partition', nirs4all.internal.optional(partition, @jsonencode), pairs{:})));
end
