function model = load_model(path)
%LOAD_MODEL Read a model that nirs4all.export wrote, in any language.
%   A model with operators of Octave, Python or R holds objects of this language. Reading them can run
%   code: open only a file that you trust.
path = nirs4all.internal.fullPath(path);
answer = nirs4all.internal.call('load_model', struct('archive', path));
model = nirs4all.internal.modelAnswer(answer, path);
end
