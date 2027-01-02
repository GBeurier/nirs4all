function [result, text] = operate(path, name, operation, root)
%OPERATE One operation of Core on the workspace PATH. TEXT is the exact answer, with the revision.
%   OPERATION is its JSON, and ROOT the pairs beside it: the revision and the identity that the caller expects.
request = nirs4all.internal.object('schema', '"nirs4all.native-workspace.v1"', 'operation', operation, root{:});
% Only the operations that predict need the library of Methods.
library = ''; if strcmp(name, 'predict_matrix'), library = nirs4all.internal.library(); end
[answer, text] = nirs4all.internal.call('workspace', struct('workspace', nirs4all.internal.fullPath(path), 'methods_library', library), request);
result = answer.result;
end
