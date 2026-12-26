function [texts, names] = parts(text)
%PARTS The exact texts of the members of a JSON object, with their NAMES, or of the items of a list.
text = strtrim(text); plain = text;
if any(plain == '\'), plain = regexprep(plain, '\\.', '__'); end
plain(mod(cumsum(plain == '"'), 2) == 1) = '_';
depth = cumsum((plain == '{') + (plain == '[')) - cumsum((plain == '}') + (plain == ']'));
ends = [find(plain == ',' & depth == 1) numel(text)]; starts = [2 ends(1:end-1) + 1];
if isempty(strtrim(text(2:end-1))), starts = []; ends = []; end
texts = arrayfun(@(from, to) strtrim(text(from:to - 1)), starts, ends, 'UniformOutput', false);
names = {};
if text(1) ~= '{', return; end
for i = 1:numel(texts)
    colon = find(plain(starts(i):ends(i)) == ':', 1);
    names{i} = jsondecode(strtrim(text(starts(i):starts(i) + colon - 2))); %#ok<AGROW>
    texts{i} = strtrim(text(starts(i) + colon:ends(i) - 1));
end
end
