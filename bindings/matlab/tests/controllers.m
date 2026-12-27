function controllers()
% Models of Octave in a recipe: several targets, weights, classes, seeds, a search and a file.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(fullfile(here, 'controllers'));
warning('off', 'Octave:shadowed-function');
[X, y, classes] = rows(); quiet = {'saveArtifacts', false};
folds = struct('split', nirs4all.operator('n4m:splitters.spxy_fold', 'n_splits', 3));
range = nirs4all.operator('unit_range'); ridge = @(varargin) struct('model', nirs4all.operator('ridge_line', varargin{:}));

% The numbers of the model alone, for two targets, also after a file and with the default parameter.
two = [y, 2 - y]; result = nirs4all.run({range, folds, ridge()}, struct('X', X, 'y', two), quiet{:}, 'randomState', 1);
low = min(X); scaled = (X - low) ./ (max(X) - low); w = ones(20, 1) / 20; center = w.' * scaled;
slope = ((scaled - center).' * (w .* (scaled - center)) + eye(4)) \ ((scaled - center).' * (w .* (two - w.' * two)));
expected = (scaled - center) * slope + w.' * two;
file = nirs4all.export(result, [tempname() '.n4a']); cleanup = onCleanup(@() delete(file));
for model = {result, file}, close(predicted(model{1}, X), expected); end
steps = struct2cell(result.run.operators); assert(strncmp(steps{1}.version, 'Octave ', 7));

% Weights go to the fit.
heavy = struct(); for i = 1:20, heavy.(sprintf('s%d', i - 1)) = 1 + 9 * (i > 10); end
step = ridge('alpha', 0.1); step.fit_inputs = struct('sample_weight', struct('values', heavy));
weighted = nirs4all.run({folds, step}, struct('X', X, 'y', y), quiet{:}, 'randomState', 1);
plain = nirs4all.run({folds, ridge('alpha', 0.1)}, struct('X', X, 'y', y), quiet{:}, 'randomState', 1);
assert(norm(predicted(weighted, X) - predicted(plain, X)) > 1e-3);

% Classes with probabilities, and a seed for each fit.
data = struct('X', X, 'y', {classes}); recipe = {folds, struct('model', nirs4all.operator('near_mean', 'noise', 0.01))};
one = nirs4all.run(recipe, data, quiet{:}, 'randomState', 7); two = nirs4all.run(recipe, data, quiet{:}, 'randomState', 7);
found = nirs4all.predict(one, X);
assert(isequal(found.class_names, {'high', 'low'}) && iscellstr(found.y_pred) && mean(strcmp(found.y_pred, classes)) > 0.8);
close(sum(found.y_proba, 2), ones(20, 1)); [~, best] = max(found.y_proba, [], 2);
assert(isequal(found.class_names(best)(:), found.y_pred(:)));
again = nirs4all.predict(two, X); assert(isequal(found.y_proba, again.y_proba));
fits = one.run.random_state.fits; assert(numel(fits) == 4 && numel(unique([fits.seed])) == 4);

% A search changes a declared parameter, and another name is refused.
search = ridge(); search.finetune_params = struct('n_trials', 3, 'model_params', struct('alpha', {{'log_float', 1e-3, 10}}));
tuned = nirs4all.run({folds, search}, struct('X', X, 'y', y), quiet{:}, 'randomState', 1);
best = nirs4all.results(tuned, 'best'); assert(~isempty(best.final.best_params));
refused(@() nirs4all.run({folds, ridge('beta', 1)}, struct('X', X, 'y', y), quiet{:}), 'beta');
refused(@() nirs4all.run({folds, struct('model', nirs4all.operator('no_such_model'))}, struct('X', X, 'y', y), quiet{:}), 'does not have it');

% A transformation says how many columns it gives, and the run gives them.
steps = {nirs4all.operator('first_columns', 'count', 3), range, ridge()};
said = nirs4all.pipelineColumns(steps, struct('X', X, 'y', y)); gives = cellfun(@(step) step.gives, said.steps(1:2), 'UniformOutput', false);
assert(isequal(gives{1}, struct('form', 'exact', 'columns', 3)) && isequal(gives{2}, struct('form', 'unknown')));
made = nirs4all.run([{folds} steps], struct('X', X, 'y', y), quiet{:}, 'randomState', 1);
assert(isequal(struct2cell(made.run.shapes), {[20; 3]; [20; 3]}));
refused(@() nirs4all.controller('predict', @(s, x) x), 'needs fit');
fprintf('controllers: targets, weights, classes, seeds, search and file of the models of Octave.\n');
end

function [X, y, classes] = rows()
state = 5; X = zeros(20, 4);
for i = 1:numel(X), state = mod(16807 * state, 2147483647); X(i) = state / 2147483647; end
y = 3 * X(:, 1) - X(:, 2); names = {'low', 'high'}; classes = names((y > median(y)) + 1).';
X = X + (y > median(y));
end

function y = predicted(model, X)
found = nirs4all.predict(model, X); y = found.y_pred;
end

function close(found, expected)
assert(isequal(size(found), size(expected)) && max(abs(found(:) - expected(:))) < 1e-9);
end

function refused(call, text)
try, call(); catch problem, assert(~isempty(strfind(problem.message, text)), problem.message); return; end %#ok<STREMP>
error('expected a refusal: %s', text);
end
