function pairs = prefixed(word, names, values)
%PREFIXED Pairs of WORD and a name, as metadata.site, and a value.
pairs = [cellfun(@(name) [word '.' name], names, 'UniformOutput', false); values]; pairs = reshape(pairs, 1, []);
end
