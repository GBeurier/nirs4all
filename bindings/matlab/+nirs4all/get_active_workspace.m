function path = get_active_workspace()
%GET_ACTIVE_WORKSPACE The folder where nirs4all.run keeps its results: NIRS4ALL_WORKSPACE, or workspace in this folder.
path = getenv('NIRS4ALL_WORKSPACE'); if isempty(path), path = 'workspace'; end
path = nirs4all.internal.fullPath(path);
end
