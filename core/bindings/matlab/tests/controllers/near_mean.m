function made = near_mean()
%NEAR_MEAN Classes by the distance to their mean, with probabilities. noise moves the means with rand.
made = nirs4all.controller('fit', @learn, 'predict_proba', @chances, 'task', 'classification', 'params', struct('noise', 0));
end

function state = learn(x, y, params, info)
state.means = zeros(numel(info.classes), size(x, 2));
for k = 1:numel(info.classes), state.means(k, :) = mean(x(y == info.classes(k), :), 1); end
if params.noise > 0, state.means = state.means + params.noise * rand(size(state.means)); end
end

function found = chances(state, x)
found = zeros(size(x, 1), size(state.means, 1));
for k = 1:size(state.means, 1), found(:, k) = exp(-sum((x - state.means(k, :)).^2, 2)); end
found = found ./ sum(found, 2);
end
