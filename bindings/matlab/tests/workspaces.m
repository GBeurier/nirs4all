function workspaces()
% Workspaces, experiments, intervals of any model, charts, several sources and runtimes.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
place = tempname(); mkdir(place); cleanup = onCleanup(@() leave(place)); %#ok<NASGU>
previous = warning('off', 'all'); restore = onCleanup(@() warning(previous)); %#ok<NASGU>
X = reshape(sin((1:150) .^ 1.5), 30, 5); y = X * [2; -1; 0.5; 0; 0]; new = X(1:4, :) + 0.01; data = struct('X', X, 'y', y);
ridge = @(alpha) {struct('model', nirs4all.operator('n4m:models.regularized.ridge', 'alpha', alpha))}; quiet = {'save_artifacts', false, 'save_charts', false};

% A run stays in its workspace, and another folder can have it.
folder = nirs4all.set_active_workspace(fullfile(place, 'ws')); assert(strcmp(nirs4all.get_active_workspace(), folder));
run = nirs4all.run(ridge(0.1), data, 'save_charts', false); expected = nirs4all.predict(run, new);
space = nirs4all.open_workspace(folder); rows = nirs4all.results(space);
same(nirs4all.model(space, rows{1}), new, expected); same(nirs4all.model(space, run.run_id), new, expected);
direct = nirs4all.workspace(space, 'predict_matrix', 'run_id', run.run_id, 'x', nirs4all.internal.matrix(new, 'x'), 'sample_ids', {'a', 'b', 'c', 'd'}, 'read_only', true);
assert(isequal(direct.y_pred(:), expected.y_pred));
nirs4all.workspace(space, 'pack', 'destination', fullfile(place, 'packed.n4a'));
moved = nirs4all.import_workspace(fullfile(place, 'packed.n4a'), fullfile(place, 'moved')); same(nirs4all.model(moved, run.run_id), new, expected);
refused(@() nirs4all.workspace(space, 'remove_run', 'run_id', run.run_id, 'read_only', true), '');
[~, text] = nirs4all.workspace(space, 'list'); state = jsondecode(text);
nirs4all.workspace(space, 'remove_run', 'run_id', run.run_id, 'expected_revision', state.revision);
refused(@() nirs4all.results(space), 'revision');
nirs4all.workspace(folder, 'save_recipe', 'recipe_id', 'a', 'pipeline', struct('pipeline', {ridge(1 / 3)}));
refused(@() nirs4all.workspace(space, 'remove_recipe', 'recipe_id', 'a', 'expected_revision', state.revision), 'revision');
[~, text] = nirs4all.workspace(folder, 'read_recipe', 'recipe_id', 'a'); assert(~isempty(strfind(text, '0.3333333333333333'))); %#ok<STREMP>
nirs4all.set_active_workspace(''); refused(@() nirs4all.open_workspace(fullfile(place, 'nowhere')), '');

% It keeps calibrations and reports.
kept = nirs4all.create_workspace(fullfile(place, 'records'), 'records'); run = nirs4all.run(ridge(0.1), data, quiet{:});
fresh = struct('X', cos(X(1:20, :) * 3), 'y', cos(X(1:20, :) * 3) * [2; -1; 0.5; 0; 0] + X(1:20, 1) / 10, 'sample_ids', {arrayfun(@(i) sprintf('n%d', i), 1:20, 'UniformOutput', false)});
calibration = nirs4all.calibrate(run, fresh, 'coverages', [0.5 0.8]);
key = nirs4all.save_workspace_calibrated_result(kept, calibration, 'name', 'first', 'metadata', struct('site', 'north'));
refused(@() nirs4all.load_workspace_calibrated_result(kept, key), 'revision');
kept = kept.path;
assert(isequaln(rmfield(nirs4all.load_workspace_calibrated_result(kept, key), 'native_json'), rmfield(calibration, 'native_json')));
report = nirs4all.robustness(run, fresh, {struct('kind', 'spectral_offset', 'severity', 1)});
assert(strcmp(nirs4all.save_workspace_robustness_report(kept, report, 'robustness_id', 'offset'), 'offset'));
assert(isequaln(nirs4all.robustness_rows(nirs4all.load_workspace_robustness_report(kept, 'offset')), nirs4all.robustness_rows(report)));
refused(@() nirs4all.load_workspace_robustness_report(kept, 'other'), 'other');

% Intervals follow the calibration, also for the predictions of another model: 1.7 is the 17th of the 20 errors.
truth = X(1:20, 1); calibration = nirs4all.calibrate_predictions(truth, truth + (0.1:0.1:2).', fresh.sample_ids, 'coverages', 0.8);
found = nirs4all.predict_calibrated(calibration, [10; 20], 'sample_ids', {'a', 'b'}); assert(all(abs(found.intervals.upper(:) - [11.7; 21.7]) < 1e-9));
metrics = nirs4all.conformal_metrics(found, [10; 30]); text = nirs4all.internal.toJSON(metrics, true); assert(~isempty(strfind(text, '0.5'))); %#ok<STREMP>
refused(@() nirs4all.predict_calibrated(calibration, [10; 20]), 'sample_ids');
classes = repmat({'a'; 'b'}, 10, 1); proba = repmat([0.9 0.1; 0.2 0.8], 10, 1);
sets = nirs4all.calibrate_predictions(classes, proba, fresh.sample_ids, 'coverages', 0.8, 'classes', {'a', 'b'});
applied = nirs4all.apply_calibration(sets, proba(1:2, :), {'x', 'y'}); assert(isequal(applied.results(1).sets, logical(eye(2))));

% Rows without names are known in their dataset, and a matrix has the names of its metadata.
bare = struct('X', fresh.X, 'y', fresh.y); calibration = nirs4all.calibrate(run, bare, 'coverages', 0.8);
refused(@() nirs4all.predict_calibrated(calibration, nirs4all.predict(run, bare)), '20 samples or units were used to calibrate');
refused(@() nirs4all.predict_calibrated(nirs4all.calibrate_predictions(truth, truth, arrayfun(@(i) sprintf('predict:%d', i), 1:20, 'UniformOutput', false)), expected, 'sample_ids', expected.sample_ids), '4 samples or units were used to calibrate');
others = nirs4all.predict_calibrated(calibration, nirs4all.predict(run, struct('X', new, 'y', y(1:4))));
assert(numel(nirs4all.internal.cells(nirs4all.conformal_metrics(others, y(1:4)))) == 1);
named = struct('X', new, 'metadata', struct('sample_id', {{'a', 'b', 'c', 'd'}}));
found = nirs4all.predict(run, named); assert(isequal(found.sample_ids(:).', {'a', 'b', 'c', 'd'}));

% An experiment is a folder that opens with its results and its model.
saved = nirs4all.save_experiment(run, fullfile(place, 'experiment')); opened = nirs4all.open_experiment(fullfile(place, 'experiment'));
assert(strcmp(nirs4all.native_json(opened), nirs4all.native_json(saved))); one = nirs4all.results(run, 'best'); two = nirs4all.results(opened, 'best');
assert(one.cv.val_score == two.cv.val_score); same(opened.model, new, nirs4all.predict(run, new));

% A chart is numbers or a picture.
assert(isstruct(nirs4all.chart('observed_predicted', 'result', run)));
picture = nirs4all.chart('observed_predicted', 'result', run, 'file', fullfile(place, 'o.svg')); assert(~isempty(strfind(fileread(picture), '<svg'))); %#ok<STREMP>
picture = dir(nirs4all.chart('spectra', 'dataset', data, 'file', fullfile(place, 's.png'))); assert(picture.bytes > 1000);
refused(@() nirs4all.chart('no_such_chart', 'result', run), 'no_such_chart');

% Several sources, with a policy for a missing one: the ridge of the sources side by side.
several = @(X, varargin) nirs4all.dataset(struct('nir', X(:, 1:3), 'vis', X(:, 4:5)), varargin{:}); policy = @(name) struct('source_id', name, 'encoder', 'identity', 'missing_policy', 'reject');
recipe = struct('steps', {{struct('method_id', 'models.regularized.ridge', 'role', 'regressor')}}, 'candidates', {{struct('alpha', 0.1)}});
model = nirs4all.run_multimodal(several(X, y), recipe, {policy('nir'), policy('vis')}); found = nirs4all.predict(model, several(new));
again = nirs4all.predict(nirs4all.load_model(nirs4all.export(model, fullfile(place, 'several.json'))), several(new)); assert(isequal(again.y_pred, found.y_pred));
expected = nirs4all.predict(run, new); assert(all(abs(found.y_pred - expected.y_pred) < 1e-10));
again = nirs4all.predict(nirs4all.retrain(model, several(X, -y)), several(new)); assert(all(abs(again.y_pred + found.y_pred) < 1e-10));

% The runtimes of a training answer from Core, which names what is missing.
absent = fullfile(place, 'absent');
refused(@() nirs4all.resolve_r_runtime(struct(), absent), ''); refused(@() nirs4all.prepare_r_runtime(struct(), absent, absent), '');
refused(@() nirs4all.bind_training_runtimes(absent, struct()), ''); refused(@() nirs4all.restore_runtimes(absent, struct(), absent), '');
disp('workspaces: runs, records, experiments, charts, several sources and runtimes.');
end

function same(model, X, expected), found = nirs4all.predict(model, X); assert(isequal(found.y_pred, expected.y_pred)); end

function refused(call, text)
try, call(); catch problem
    assert(strncmp(problem.identifier, 'nirs4all:', 9) && (isempty(text) || ~isempty(strfind(problem.message, text))), problem.message); return %#ok<STREMP>
end
error('expected a refusal: %s', text);
end

function leave(place), nirs4all.set_active_workspace(''); rmdir(place, 's'); end
