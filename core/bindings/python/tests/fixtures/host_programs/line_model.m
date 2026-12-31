function made = line_model()
%LINE_MODEL Least squares with an intercept and a ridge, for the tests of the Octave program.
made = nirs4all.controller('fit', @learn, 'predict', @(state, x) (x - state.mean_x) * state.slope + state.mean_y);
end

function state = learn(x, y, params)
printf('printed by a library\n');
state.draw = rand() + randn();
state.mean_x = mean(x, 1); state.mean_y = mean(y, 1);
x = x - state.mean_x;
state.slope = (x.' * x + params.alpha * eye(size(x, 2))) \ (x.' * (y - state.mean_y));
end
