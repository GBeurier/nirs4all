function value = importWorkspace(archive, destination, cli)
%IMPORTWORKSPACE Unpack a Core workspace archive into an absent project path.
if nargin < 3, cli = ''; end
value = nirs4all.Workspace.importSnapshot(archive, destination, cli);
end
