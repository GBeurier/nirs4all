function [names, values] = named(value, what)
%NAMED The names and the values of a struct, of a containers.Map or of a table, with one entry for each column.
if isa(value, 'table'), value = table2struct(value, 'ToScalar', true); end
if isa(value, 'containers.Map'), names = value.keys(); values = value.values();
elseif isstruct(value) && isscalar(value), names = reshape(fieldnames(value), 1, []); values = reshape(struct2cell(value), 1, []);
else, error('nirs4all:Argument', '%s is a struct with one field for each column', what);
end
end
