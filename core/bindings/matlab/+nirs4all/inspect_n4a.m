function found = inspect_n4a(path)
%INSPECT_N4A What a .n4a file holds: its format, its members and the parts of its model. No model is loaded.
found = nirs4all.internal.call('inspect_n4a', struct('archive', nirs4all.internal.fullPath(path)));
end
