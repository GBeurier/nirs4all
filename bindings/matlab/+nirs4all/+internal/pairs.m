function options = pairs(values)
%PAIRS Turn name and value pairs into a struct without expanding cell arrays.
if mod(numel(values), 2), error('nirs4all:Argument', 'Give the options in pairs: a name and a value'); end
options = struct();
for i = 1:2:numel(values), options.(values{i}) = values{i + 1}; end
end
