function [columns, rest] = under(names, columns, word)
%UNDER The columns whose name starts with WORD and a point, and the rest of their names.
own = strncmp(names, [word '.'], numel(word) + 1); columns = columns(own);
rest = cellfun(@(name) name(numel(word) + 2:end), names(own), 'UniformOutput', false);
end
