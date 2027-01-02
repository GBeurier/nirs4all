function progress()
% The functions of a user that follow a run and a search, and stop them. Only Octave has them.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
if isempty(getenv('NIRS4ALL_CORE_CLI')) || isempty(getenv('N4M_LIBRARY_PATH')), disp('progress: needs NIRS4ALL_CORE_CLI and N4M_LIBRARY_PATH'); return; end
global seen %#ok<GVMIS>
X = reshape(sin((1:120) .^ 1.5), 24, 5); data = struct('X', X, 'y', X * [2; -1; 0.5; 0; 0]); quiet = {'save_artifacts', false, 'random_state', 3};
model = struct('model', nirs4all.operator('n4m:models.regularized.ridge', 'alpha', 0.1), 'name', 'ridge');
recipe = {struct('split', 'kfold', 'params', struct('n_splits', 3)), model};

seen = {}; result = nirs4all.run(recipe, data, quiet{:}, 'progress', @keep);
assert(strcmp(result.best.name, 'ridge') && ~isempty(seen) && seen{end}.folds_total == 3);
refused(@() nirs4all.run(recipe, data, quiet{:}, 'progress', @(task) error('enough')), 'enough');

seen = {}; space = containers.Map({'ridge.alpha'}, {struct('type', 'float', 'low', 0.01, 'high', 10, 'log', true)});
tuning = struct('n_trials', 6, 'metric', 'rmse', 'space', {space}, 'progress_callback', @(found) keep(found) < 2);
refused(@() nirs4all.run(recipe, data, quiet{:}, 'tuning', tuning), 'cancelled');
assert(numel(seen) == 2 && isfield(seen{1}.checkpoint, 'trials'));
fprintf('progress: a run and a search are followed and stopped.\n');
end

function count = keep(told)
global seen %#ok<GVMIS>
seen{end + 1} = told; count = numel(seen);
end

function refused(call, message)
try, call(); catch failure, assert(~isempty(strfind(failure.message, message)), failure.message); return; end %#ok<STREMP>
error('nirs4all:Test', 'This call should have been refused');
end
