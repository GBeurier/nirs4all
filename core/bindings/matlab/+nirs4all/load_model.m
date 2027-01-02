function model = load_model(path)
%LOAD_MODEL Read a model that nirs4all.export wrote, in any language, with its scores when the file holds them.
%   A model with operators of Octave, Python or R holds objects of this language. Reading them can run
%   code: open only a file that you trust.
model = nirs4all.internal.openModel(nirs4all.internal.fullPath(path), {});
end
