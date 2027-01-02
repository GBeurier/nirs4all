function value = metric(value)
%METRIC A metric of the user as Core names it. The name of a metric of Core stays as it is.
%   A function takes the measured and the predicted values, with one column for each target. An object has a method
%   score(measured, predicted), and its public properties go with it. serve_host calls them.
if isa(value, 'function_handle')
    text = func2str(value);
    if text(1) ~= '@', value = struct('class', ['octave:' text]); return; end
    held = builtin('functions', value); held = held.workspace{1};   % a file of the user can have this name
    value = struct('class', 'octave:anonymous', 'name', 'metric', 'params', struct('function', text, 'values', shaped(held)));
elseif ~isstruct(value) && ~ischar(value) && ismethod(value, 'score')
    own = struct();
    for name = sort(properties(value)).', own.(name{1}) = value.(name{1}); end
    value = struct('class', ['octave:' class(value)], 'params', shaped(own));
end
end

% The values that a metric holds, where a matrix is a list of rows: a vector stays a row or a column.
function values = shaped(values)
for name = fieldnames(values).'
    value = values.(name{1});
    if isnumeric(value) && ~isscalar(value) && ismatrix(value), values.(name{1}) = num2cell(double(value), 2);
    elseif ~(ischar(value) || (isnumeric(value) || islogical(value)) && isscalar(value))
        error('nirs4all:Argument', 'A metric holds numbers, matrices, texts and true or false, and %s is a %s: write it in a function file', name{1}, class(value));
    end
end
end
