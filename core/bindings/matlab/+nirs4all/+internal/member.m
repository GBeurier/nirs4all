function text = member(text, name)
%MEMBER The exact text of one member of a JSON object, or '' when it is absent or null.
[texts, names] = nirs4all.internal.parts(text); found = strcmp(names, name);
text = ''; if any(found) && ~strcmp(texts{find(found, 1)}, 'null'), text = texts{find(found, 1)}; end
end
