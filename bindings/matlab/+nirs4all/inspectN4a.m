function found = inspectN4a(path)
%INSPECTN4A What a .n4a file holds: its format, its members and the parts of its model. No model is loaded.
found = nirs4all.internal.call('n4a-inspect', struct('archive', nirs4all.internal.fullPath(path)));
end
