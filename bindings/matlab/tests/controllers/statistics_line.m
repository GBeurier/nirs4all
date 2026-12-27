function made = statistics_line()
made = nirs4all.controller('fit', @learn, 'predict', @(beta, x) [ones(size(x, 1), 1), x] * beta);
end

function beta = learn(x, y)
pkg load statistics
beta = regress(y, [ones(size(x, 1), 1), x]);
end
