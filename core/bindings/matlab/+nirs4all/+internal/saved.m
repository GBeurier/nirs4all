function path = saved(results, select, content, o, path)
%SAVED Write what answers the question CONTENT in the file PATH, whose suffix gives the format.
[~, ~, suffix] = fileparts(path); o.format = lower(suffix(2:end));
text = nirs4all.internal.request('what', 'save', o);
found = results.ask(select, [text(1:end - 1) ',"content":' content '}']);
path = nirs4all.internal.fullPath(path); nirs4all.internal.writeBytes(path, found.files(1).bytes);
end
