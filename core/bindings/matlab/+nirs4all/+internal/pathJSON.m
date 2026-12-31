function text = pathJSON(path)
%PATHJSON JSON text of a full path, or '' for none.
text = ''; if ~isempty(path), text = jsonencode(nirs4all.internal.fullPath(path)); end
end
