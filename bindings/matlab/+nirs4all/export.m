function path = export(object, path)
%EXPORT Write a model to a .n4a file, or the record of a run to a .json file.
%   OBJECT is what nirs4all.run, nirs4all.retrain or nirs4all.runMultimodal returned, or a session. A
%   multimodal model has a .json file. PATH is the file: a name without a suffix gets .n4a.
model = nirs4all.internal.asModel(object);
if strcmp(model.kind, 'fit'), nirs4all.internal.writeBytes(path, model.archive); return; end
command = 'pipeline-export'; if strcmp(model.kind, 'multimodal'), command = 'native-multimodal-export'; end
made = nirs4all.internal.call(command, struct('destination', nirs4all.internal.fullPath(path)), model.native_json);
if isfield(made, 'path'), path = made.path; end
end
