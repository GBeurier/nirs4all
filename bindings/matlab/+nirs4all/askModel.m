function [answer, nativeJson] = askModel(operation, model, names, texts, options)
%ASKMODEL Ask Core about the final model of a run, or about its .n4a file.
%   NAMES and TEXTS are the other members of the request. OPTIONS holds methodsLibrary, cli
%   and, for a calibration, archive. The warnings of the answer are given as warnings.
flags = struct();
if isstruct(model), model = nirs4all.pipelineModel(model); end
if isa(model, 'nirs4all.NativePipeline')
    if isempty(options.methodsLibrary), options.methodsLibrary = model.methodsLibrary; end
    if isempty(options.cli), options.cli = model.coreCli; end
    names = [{'model'} names]; texts = [{model.nativeJson} texts];
elseif ischar(model)
    flags.archive = model;
else
    error('nirs4all:Pipeline', 'The model is the result of runPipeline, or the path of its .n4a file');
end
if isfield(options, 'archive') && ~isempty(options.archive)
    if ~isfield(flags, 'archive')
        error('nirs4all:Pipeline', 'Write the model to a .n4a file with export, and give this file as the model');
    end
    flags.destination = options.archive;
end
flags.methods_library = nirs4all.methodsLibrary(options.methodsLibrary);
flags.run_id = nirs4all.temporaryRunId('run:matlab:audit:');
members = [names; texts];
[answer, nativeJson] = nirs4all.workflowCli(options.cli, operation, nirs4all.requestJSON(members{:}), flags);
nirs4all.showWarnings(answer);
end
