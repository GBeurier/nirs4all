function table_ = native(names, columns)
%NATIVE A table of this language: a struct with one field for each column in Octave, and a table in MATLAB.
if exist('OCTAVE_VERSION', 'builtin') == 5, table_ = cell2struct(columns(:), names(:), 1);
elseif isempty(names), table_ = table();
else, table_ = table(columns{:}, 'VariableNames', names);
end
end
