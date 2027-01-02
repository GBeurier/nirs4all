function made = first_value()
%FIRST_VALUE The target of the first training row, for numbers and for classes.
made = nirs4all.controller('fit', @(x, y) y(1), 'predict', @(value, x) repmat(value, size(x, 1), 1), ...
    'task', {'regression', 'classification'});
end
