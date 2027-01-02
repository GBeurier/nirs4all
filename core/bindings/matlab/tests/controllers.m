function controllers()
% Models of Octave in a recipe: several targets, weights, classes, seeds, a search and a file.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(fullfile(here, 'controllers'));
warning('off', 'Octave:shadowed-function');
[X, y, classes] = rows(); quiet = {'save_artifacts', false};
folds = struct('split', nirs4all.operator('n4m:splitters.spxy_fold', 'n_splits', 3));
range = nirs4all.operator('unit_range'); ridge = @(varargin) struct('model', nirs4all.operator('ridge_line', varargin{:}));

% The numbers of the model alone, for two targets, also after a file and with the default parameter.
two = [y, 2 - y]; result = nirs4all.run({range, folds, ridge()}, struct('X', X, 'y', two), quiet{:}, 'random_state', 1);
low = min(X); scaled = (X - low) ./ (max(X) - low); w = ones(20, 1) / 20; center = w.' * scaled;
slope = ((scaled - center).' * (w .* (scaled - center)) + eye(4)) \ ((scaled - center).' * (w .* (two - w.' * two)));
expected = (scaled - center) * slope + w.' * two;
file = nirs4all.export(result, [tempname() '.n4a']); cleanup = onCleanup(@() delete(file));
for model = {result, file}, close(predicted(model{1}, X), expected); end
steps = struct2cell(told(result).extra.operators); assert(strncmp(steps{1}.version, 'Octave ', 7));

% Weights go to the fit.
heavy = struct(); for i = 1:20, heavy.(sprintf('s%d', i - 1)) = 1 + 9 * (i > 10); end
step = ridge('alpha', 0.1); step.fit_inputs = struct('sample_weight', struct('values', heavy));
weighted = nirs4all.run({folds, step}, struct('X', X, 'y', y), quiet{:}, 'random_state', 1);
line = ridge_line(); state = line.fit(X, y, struct('alpha', 0.1), struct('weights', [ones(10, 1); 10 * ones(10, 1)]));
close(predicted(weighted, X), line.predict(state, X));

% Classes with probabilities, and a seed for each fit.
data = struct('X', X, 'y', {classes}); recipe = {folds, struct('model', nirs4all.operator('near_mean', 'noise', 0.01))};
one = nirs4all.run(recipe, data, quiet{:}, 'random_state', 7); two = nirs4all.run(recipe, data, quiet{:}, 'random_state', 7);
found = nirs4all.predict(one, X);
assert(isequal(found.classes(:).', {'high', 'low'}) && iscellstr(found.predicted) && mean(strcmp(found.predicted, classes)) > 0.8);
close(sum(found.probabilities, 2), ones(20, 1)); [~, best] = max(found.probabilities, [], 2);
assert(isequal(found.classes(best)(:), found.predicted(:)));
again = nirs4all.predict(two, X); assert(isequal(found.probabilities, again.probabilities));
fits = told(one).random_state.fits; assert(numel(fits) == 4 && numel(unique([fits.seed])) == 4);

% A fit reads the axis and its rows, and predictions read their own metadata.
offset = (0:19).'; waves = 501:504; metadata = struct('offset', offset, 'dry', offset < 16);
grouped = nirs4all.dataset(X, y, 'metadata', metadata, 'groups', floor(offset / 2), 'wavelengths', waves);
step = struct('model', nirs4all.operator('row_offset'));
run = nirs4all.run({struct('split', 'kfold', 'params', struct('n_splits', 2)), step}, grouped, quiet{:});
fresh = nirs4all.dataset(X, [], 'metadata', struct('offset', y), 'wavelengths', waves);
close(predicted(run, fresh), mean(y - offset) + 501 + y);

% Metadata removes two groups before the split. The fitted filter uses the target of its training rows.
dry = struct('exclude', nirs4all.operator('dry_rows')); halves = struct('split', nirs4all.operator('grouped_halves'));
run = nirs4all.run({dry, halves, ridge()}, grouped, quiet{:});
rows = run.fold_samples; held = rows.sample_ids(strcmp(rows.fold, rows.fold{1}) & strcmp(rows.role, 'predicted'));
assert(isequal(held(:), arrayfun(@(i) sprintf('s%d', i), [0; 1; 4; 5; 8; 9; 12; 13], 'UniformOutput', false)));
close(predicted(run, fresh), direct(X(1:16, :), y(1:16), X, 1));
data = struct('X', X, 'y', y); keep = y > mean(y);
run = nirs4all.run({folds, struct('exclude', nirs4all.operator('above_mean')), ridge()}, data, quiet{:});
close(predicted(run, X), direct(X(keep, :), y(keep), X, 1));

% A named function handle changes rows, or makes copies for training.
run = nirs4all.run({folds, @halve, struct('model', @ridge_line)}, data, quiet{:});
close(predicted(run, X), direct(X / 2, y, X / 2, 1));
copies = struct('sample_augmentation', struct('transformers', {{@halve}}, 'count', 1));
run = nirs4all.run({folds, copies, ridge()}, data, quiet{:});
close(predicted(run, X), direct([X; X / 2], [y; y], X, 1));

% Two workers search a grid. The final parameter also goes to retraining.
step = ridge(); step.('_grid_') = struct('alpha', [1, 2]); step.refit_params = struct('alpha', 0.1);
run = nirs4all.run({folds, step}, data, quiet{:}, 'n_jobs', 2, 'random_state', 7);
grid = run.models; assert(isequal(sort(arrayfun(@(k) grid(k).params.alpha, 1:numel(grid))), [1 2]));
expected = direct(X, y, X, 0.1); close(predicted(run, X), expected);
why = nirs4all.explain(run, X, 'sample_indices', [0, 1], 'n_permutations', 3);
close(sum(squeeze(why.attributions), 2) + why.expected_value(:), expected(1:2));
other = nirs4all.retrain(nirs4all.export(run, file), struct('X', X, 'y', y + 3));
close(predicted(other, X), expected + 3);

% Each source goes through the transformation.
sources = struct('a', X(:, 1:2), 'b', X(:, 3:4));
run = nirs4all.run({folds, @halve, ridge()}, struct('X', sources, 'y', y), quiet{:});
close(predicted(run, struct('X', sources)), direct(X / 2, y, X / 2, 1));

% Each base gives one column to the last model, or a prediction to correct.
column = @(i) nirs4all.operator('ColumnModel', 'index', i);
branches = {{struct('model', column(1))}, {struct('model', column(2))}};
stack = nirs4all.run({folds, struct('branch', {branches}), struct('merge', 'predictions'), ridge()}, data, quiet{:});
close(predicted(stack, X), direct(X(:, 1:2), y, X(:, 1:2), 1));
residual = struct('base', column(1), 'learner', nirs4all.operator('ridge_line'), 'gate', false);
run = nirs4all.run({folds, struct('residual', residual)}, data, quiet{:});
close(predicted(run, X), X(:, 1) + direct(X, y - X(:, 1), X, 1));

% The statistics package is optional. Only the coefficients need to cross processes.
if any(cellfun(@(p) strcmp(p.name, 'statistics'), pkg('list')))
    pkg load statistics
    design = [ones(size(X, 1), 1), X];
    run = nirs4all.run({folds, struct('model', @statistics_line)}, data, quiet{:});
    close(predicted(run, X), design * regress(y, design));
else
    fprintf('Skipping regress: the statistics package is absent.\n');
end

% A search changes a declared parameter, and another name is refused.
search = ridge(); search.finetune_params = struct('n_trials', 3, 'model_params', struct('alpha', {{'log_float', 1e-3, 10}}));
tuned = nirs4all.run({folds, search}, struct('X', X, 'y', y), quiet{:}, 'random_state', 1);
close(predicted(tuned, X), direct(X, y, X, tuned.best.params.alpha));
refused(@() nirs4all.run({folds, ridge('beta', 1)}, struct('X', X, 'y', y), quiet{:}), 'beta');
refused(@() nirs4all.run({folds, struct('model', nirs4all.operator('no_such_model'))}, struct('X', X, 'y', y), quiet{:}), 'does not have it');

% A transformation says how many columns it gives, and the run gives them.
steps = {nirs4all.operator('first_columns', 'count', 3), range, ridge()};
said = nirs4all.pipeline_columns(steps, struct('X', X, 'y', y)); gives = cellfun(@(step) step.gives, said.steps(1:2), 'UniformOutput', false);
assert(isequal(gives{1}, struct('form', 'exact', 'columns', 3)) && isequal(gives{2}, struct('form', 'unknown')));
made = nirs4all.run([{folds} steps], struct('X', X, 'y', y), quiet{:}, 'random_state', 1);
shapes = struct2cell(told(made).extra.shapes); assert(numel(shapes) == 2 && all(cellfun(@(shape) isequal(shape(:), [20; 3]), shapes)) && made.best.n_features == 3);
refused(@() nirs4all.controller('predict', @(s, x) x), 'needs fit');
fprintf('controllers: rows, models, searches and files of Octave.\n');
end

function [X, y, classes] = rows()
state = 5; X = zeros(20, 4);
for i = 1:numel(X), state = mod(16807 * state, 2147483647); X(i) = state / 2147483647; end
y = 3 * X(:, 1) - X(:, 2); names = {'low', 'high'}; classes = names((y > median(y)) + 1).';
X = X + (y > median(y));
end

function y = predicted(model, X)
found = nirs4all.predict(model, X); y = found.predicted;
end

% What the run says of itself.
function found = told(run)
answer = run.recall({}, 'facts'); runs = nirs4all.internal.cells(nirs4all.internal.fromJSON(nirs4all.internal.member(answer.record, 'runs'))); found = runs{1};
end

function close(found, expected)
assert(isequal(size(found), size(expected)) && max(abs(found(:) - expected(:))) < 1e-9);
end

function refused(call, text)
try, call(); catch problem, assert(~isempty(strfind(problem.message, text)), problem.message); return; end %#ok<STREMP>
error('expected a refusal: %s', text);
end

function found = direct(X, y, fresh, alpha)
line = ridge_line();
state = line.fit(X, y, struct('alpha', alpha), struct('weights', []));
found = line.predict(state, fresh);
end
