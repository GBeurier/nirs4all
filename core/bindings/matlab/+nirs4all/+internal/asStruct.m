function made = asStruct(names, columns)
%ASSTRUCT A struct with these names, which MATLAB makes names of fields.
if exist('OCTAVE_VERSION', 'builtin') ~= 5, names = matlab.lang.makeValidName(names); end
made = cell2struct(columns(:), names(:), 1);
end
