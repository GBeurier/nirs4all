function text = request(key, name, o, lists)
%REQUEST JSON of an operation or of a question: NAME under KEY, and the options of the struct O.
%   An option in LISTS is always a list, also when the user gives one value.
pairs = {key, jsonencode(name)};
if nargin < 3, o = struct(); end
if nargin < 4, lists = {}; end
for option = fieldnames(o).'
    value = o.(option{1});
    if any(strcmp(option{1}, lists)), value = nirs4all.internal.list(value); else, value = nirs4all.internal.toJSON(value); end
    pairs = [pairs {option{1}, value}]; %#ok<AGROW>
end
text = nirs4all.internal.object(pairs{:});
end
