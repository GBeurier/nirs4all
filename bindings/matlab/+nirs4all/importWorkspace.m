function made = importWorkspace(archive, path)
%IMPORTWORKSPACE Unpack a workspace that the operation 'pack' of nirs4all.workspace wrote, in a new folder.
nirs4all.workspace(path, 'unpack', 'archive', archive); made = nirs4all.openWorkspace(path);
end
