function model = asModel(model)
%ASMODEL What a user gives as a model: results, one of their models, a session, or the path or the bytes of a file.
if isa(model, 'nirs4all.internal.Session')
    if isempty(model.model), error('nirs4all:Argument', 'This session has no model yet: call session.run(dataset)'); end
    model = model.model;
end
if isa(model, 'uint8')
    kept = nirs4all.internal.Folder(); path = kept.at('model.n4a');
    nirs4all.internal.writeBytes(path, model); model = nirs4all.internal.Results({path}, {kept});
elseif nirs4all.internal.isPath(model)
    model = nirs4all.internal.Results({nirs4all.internal.fullPath(model)}, {});
end
if ~isa(model, 'nirs4all.internal.Results') && ~isa(model, 'nirs4all.internal.Model')
    error('nirs4all:Argument', 'The model is the result of nirs4all.run, one of its models, a session, or the path or the bytes of a .n4a file');
end
end
