function [options, kept] = modelFlags(model, what)
%MODELFLAGS The options of a command that computes with a model. KEPT has the temporary folders of this model: hold it until the command has run.
model = nirs4all.internal.asModel(model); [options, kept] = model.place(); more = nirs4all.internal.flags(what);
for name = fieldnames(more).', options.(name{1}) = more.(name{1}); end
end
