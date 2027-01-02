function model = modelAnswer(answer, path)
%MODELANSWER Wrap the record or the archive returned by Core.
if isfield(answer, 'kind') || isfield(answer, 'path')
    model = nirs4all.internal.Model('fit', path);
else
    model = nirs4all.internal.Model('run', answer);
end
end
