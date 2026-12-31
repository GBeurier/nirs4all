function answer = warn(answer)
%WARN Give the field `warnings` of an answer of Core as warnings.
if ~isstruct(answer) || ~isfield(answer, 'warnings'), return; end
for message = nirs4all.internal.cells(answer.warnings), warning('nirs4all:Core', '%s', message{1}); end
end
