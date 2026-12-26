function model = loadModel(path, varargin)
%LOADMODEL Read the .n4a file of a run (a NativePipeline) or of one fit (a FittedModel).
%   MODEL is [] when another part of the ecosystem wrote the file.
p = inputParser(); addParameter(p, 'cli', ''); addParameter(p, 'methodsLibrary', '');
parse(p, varargin{:});
[answer, ~, cli] = nirs4all.workflowCli(p.Results.cli, 'model-file', '', struct('archive', path));
library = nirs4all.methodsLibrary(p.Results.methodsLibrary);
switch char(answer.kind)
    case 'run', model = nirs4all.NativePipeline.load(path, 'cli', cli, 'methodsLibrary', library);
    case 'fit', model = nirs4all.FittedModel(path, cli, library);
    otherwise, model = [];
end
end
