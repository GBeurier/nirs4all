function made = unit_range()
%UNIT_RANGE Columns between 0 and 1 on the training rows.
made = nirs4all.controller('fit', @(x) struct('low', min(x, [], 1), 'high', max(x, [], 1)), ...
    'transform', @(state, x) (x - state.low) ./ (state.high - state.low));
end
