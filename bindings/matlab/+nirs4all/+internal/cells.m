function value = cells(value)
%CELLS Cell array of a decoded JSON list, whose shape in jsondecode follows its values.
if isempty(value), value = {}; elseif ischar(value), value = {value}; elseif ~iscell(value), value = num2cell(value(:)).'; end
value = value(:).';
end
