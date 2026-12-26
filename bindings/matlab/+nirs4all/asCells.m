function value = asCells(value)
%ASCELLS Cell array of a decoded JSON list, whose shape in jsondecode follows its values.
if isempty(value), value = {}; elseif isstruct(value), value = num2cell(value(:)).'; end
end
