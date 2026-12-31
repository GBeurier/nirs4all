function path = set_active_workspace(path)
%SET_ACTIVE_WORKSPACE Choose the folder where nirs4all.run keeps its results. [] goes back to the default.
if nargin < 1 || isempty(path), path = ''; end
setenv('NIRS4ALL_WORKSPACE', nirs4all.internal.fullPath(path)); path = nirs4all.get_active_workspace();
end
