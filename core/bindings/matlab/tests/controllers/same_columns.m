function made = same_columns()
%SAME_COLUMNS The spectra as they are, as the predictions of several targets.
made = nirs4all.controller('fit', @(x, y) 0, 'predict', @(state, x) x, 'multi_output', true);
end
