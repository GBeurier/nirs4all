function path = setActiveWorkspace(path)
%SETACTIVEWORKSPACE Choose the folder where nirs4all.run keeps its results. [] goes back to the default.
if isempty(path), path = ''; end
setenv('NIRS4ALL_WORKSPACE', nirs4all.internal.fullPath(path)); path = nirs4all.getActiveWorkspace();
end
