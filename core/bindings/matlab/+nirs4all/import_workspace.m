function made = import_workspace(archive, path)
%IMPORT_WORKSPACE Unpack a workspace that workspace.export wrote, in a new folder.
nirs4all.workspace(path, 'unpack', 'archive', archive); made = nirs4all.open_workspace(path);
end
