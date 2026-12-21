function value = openWorkspace(path, cli)
%OPENWORKSPACE Open a verified, revision-pinned Core native workspace.
if nargin < 2, cli = ''; end
value = nirs4all.Workspace(path, cli);
end
