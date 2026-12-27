function path = fullPath(path)
%FULLPATH The path from the root, also of a file that does not exist yet. '' stays ''.
path = char(path);
if isempty(path) || path(1) == '/' || (ispc && (path(1) == '\' || any(path == ':'))), return; end
path = fullfile(pwd(), path);
end
