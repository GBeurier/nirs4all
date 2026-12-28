function made = ridge_line()
%RIDGE_LINE Ridge with an intercept, for one or several targets and with weights.
made = nirs4all.controller('fit', @learn, 'predict', @(state, x) x * state.slope + state.level, ...
    'multi_output', true, 'weights', true, 'params', struct('alpha', 1));
end

function state = learn(x, y, params, info)
printf('printed by a library\n');
w = info.weights; if isempty(w), w = ones(size(x, 1), 1); end
w = w / sum(w); center = w.' * x; level = w.' * y; x = x - center;
state.slope = (x.' * (w .* x) + params.alpha * eye(size(x, 2))) \ (x.' * (w .* (y - level)));
state.level = level - center * state.slope;
end
