function model = loadModel(path)
%LOADMODEL Read a model that nirs4all.export wrote, in any language.
%   A model with operators of Octave, Python or R holds objects of this language. Reading them can run
%   code: open only a file that you trust.
path = nirs4all.internal.fullPath(path);
if exist(path, 'file') ~= 2, error('nirs4all:Argument', 'There is no file %s', path); end
[~, ~, suffix] = fileparts(path);
if strcmpi(suffix, '.json')
    text = fileread(path);
    if ~isempty(nirs4all.internal.member(text, 'target_models')), model = nirs4all.internal.Model('multimodal', nirs4all.internal.call('native-multimodal-load', struct(), text));
    else, model = nirs4all.internal.Model('run', nirs4all.internal.call('pipeline-load', struct(), text)); end
    return
end
answer = nirs4all.internal.call('model-file', struct('archive', path));
switch char(answer.kind)
    case 'run', model = nirs4all.internal.Model('run', nirs4all.internal.call('pipeline-load', struct('archive', path)));
    case 'fit', model = nirs4all.internal.Model('fit', path);
    otherwise, error('nirs4all:Argument', '%s holds no model of a run: nirs4all.inspectN4a lists what a .n4a file has', path);
end
end
