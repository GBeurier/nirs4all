function value = cells(value, missing)
%CELLS Cell array of a decoded JSON list, whose shape in jsondecode follows its values.
if isempty(value), value = {}; elseif ischar(value), value = {value}; elseif ~iscell(value), value = num2cell(value(:)).'; end
value = value(:).';
% In a text column jsondecode represents null by []. Write it back as a missing cell.
if nargin > 1, value(cellfun(@isempty, value)) = {missing}; end
end
