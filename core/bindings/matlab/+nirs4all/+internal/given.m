function o = given(known, values)
%GIVEN The options that the user gave, as a struct. KNOWN has their names.
%   They are pairs of a name and a value. A value without a name before it is the first option. An empty value is
%   no value: Core then uses its own.
if mod(numel(values), 2), values = [known(1) values]; end
o = struct();
for i = 1:2:numel(values)
    if ~any(strcmp(values{i}, known))
        error('nirs4all:Argument', 'Give the options in pairs, a name and a value: %s', strjoin(known, ', '));
    end
    if ~isempty(values{i + 1}), o.(values{i}) = values{i + 1}; end
end
end
