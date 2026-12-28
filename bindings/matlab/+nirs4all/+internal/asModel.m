function model = asModel(model, select)
%ASMODEL What a user gives as a model: a result, a session, or the path of a file.
if isa(model, 'nirs4all.internal.Session')
    if isempty(model.model), error('nirs4all:Argument', 'This session has no model yet: call session.run(dataset)'); end
    model = model.model;
end
if nirs4all.internal.isPath(model), model = nirs4all.load_model(model); end
if ~isa(model, 'nirs4all.internal.Model')
    error('nirs4all:Argument', 'The model is the result of nirs4all.run, a session, or the path of a .n4a file');
end
if (nargin < 2 || select) && strcmp(model.kind, 'runs'), model = nirs4all.model(model); end
end
