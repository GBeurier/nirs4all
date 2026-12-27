function made = createWorkspace(path, projectId)
%CREATEWORKSPACE A new workspace in the folder PATH, with a name for the project.
if nargin < 2, projectId = 'workspace'; end
nirs4all.workspace(path, 'create', 'projectId', projectId); made = nirs4all.openWorkspace(path);
end
