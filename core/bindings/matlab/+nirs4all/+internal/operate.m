function [result, text] = operate(path, name, operation, root, flags)
%OPERATE One operation of Core on the workspace PATH. TEXT is the exact answer, with the revision.
%   OPERATION is its JSON, and ROOT the pairs beside it: the revision and the identity that the caller expects.
%   FLAGS has the files of the datasets that it names.
request = nirs4all.internal.object('schema', '"nirs4all.native-workspace.v1"', 'operation', operation, root{:});
% Only the operations that predict need the library of Methods.
if strcmp(name, 'predict_matrix'), flags.methods_library = nirs4all.internal.library(); end
flags.workspace = nirs4all.internal.fullPath(path);
[answer, text] = nirs4all.internal.call('workspace', flags, request);
result = answer.result;
end
