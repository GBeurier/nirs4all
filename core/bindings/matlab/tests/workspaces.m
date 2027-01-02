function workspaces()
% Workspaces, saved results, intervals of any model, charts, several sources and runtimes.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
place = tempname(); mkdir(place); cleanup = onCleanup(@() leave(place)); %#ok<NASGU>
previous = warning('off', 'all'); restore = onCleanup(@() warning(previous)); %#ok<NASGU>
X = reshape(sin((1:150) .^ 1.5), 30, 5); y = X * [2; -1; 0.5; 0; 0]; new = X(1:4, :) + 0.01; data = struct('X', X, 'y', y);
ridge = @(alpha) {struct('model', nirs4all.operator('n4m:models.regularized.ridge', 'alpha', alpha))}; quiet = {'save_artifacts', false, 'save_charts', false};

% A run stays in its workspace, and another folder can have it.
folder = nirs4all.set_active_workspace(fullfile(place, 'ws')); assert(strcmp(nirs4all.get_active_workspace(), folder));
run = nirs4all.run(ridge(0.1), data, 'save_charts', false); expected = nirs4all.predict(run, new); id = run.best.run;
space = nirs4all.open_workspace(folder); stored = space.results(); assert(count(stored.runs) == 1);
same(stored, new, expected); same(stored.models.top(1)(1), new, expected); same(space.results('run', id), new, expected);
assert(strcmp(stored.best.run, id) && stored.best.score('cv.rmse') == run.best.score('cv.rmse'));
direct = nirs4all.workspace(space, 'predict_matrix', 'run', id, 'dataset', struct('X', new, 'sample_ids', {{'a', 'b', 'c', 'd'}}), 'read_only', true);
assert(isequal(direct.y_pred(:), expected.predicted));
moved = nirs4all.import_workspace(space.export(fullfile(place, 'packed.n4a')), fullfile(place, 'moved')); same(moved.results('run', id), new, expected);
refused(@() nirs4all.workspace(space, 'remove_run', 'run', id, 'read_only', true), '');
% A second object does not see what the first one writes: it says so, and is opened again.
other = nirs4all.open_workspace(folder); space.remove_run(id); assert(space.revision > other.revision);
found = space.results(); assert(count(found.runs) == 0); refused(@() other.save_recipe('a', ridge(1)), 'revision');
% Nor do the results that were opened before.
refused(@() stored.save(fullfile(place, 'later')), 'revision'); refused(@() nirs4all.predict(stored, new), 'revision');
assert(strcmp(space.save_recipe('a', struct('pipeline', {ridge(1 / 3)}), 'category', 'calibration', 'tags', {'corn', 'dry'}), 'a'));
refused(@() nirs4all.workspace(space, 'remove_recipe', 'recipe_id', 'a', 'expected_revision', other.revision), 'revision');
[~, text] = nirs4all.workspace(folder, 'read_recipe', 'recipe_id', 'a'); assert(~isempty(strfind(text, '0.3333333333333333'))); %#ok<STREMP>
assert(count(space.find_recipes('tags', 'corn')) == 1 && count(space.find_recipes('category', 'other')) == 0 && ~isempty(space.recipe('a')));
space.remove_recipe('a'); assert(count(space.find_recipes()) == 0);
nirs4all.set_active_workspace(''); refused(@() nirs4all.open_workspace(fullfile(place, 'nowhere')), '');

% It sorts its runs by project, and takes results and predictions.
projects(place, nirs4all.run(ridge(0.1), data, quiet{:}), nirs4all.run(ridge(100), data, quiet{:}), new);

% It keeps calibrations and reports.
kept = nirs4all.create_workspace(fullfile(place, 'records'), 'records'); run = nirs4all.run(ridge(0.1), data, quiet{:});
fresh = struct('X', cos(X(1:20, :) * 3), 'y', cos(X(1:20, :) * 3) * [2; -1; 0.5; 0; 0] + X(1:20, 1) / 10, 'sample_ids', {arrayfun(@(i) sprintf('n%d', i), 1:20, 'UniformOutput', false)});
calibration = nirs4all.calibrate(run, fresh, 'coverages', [0.5 0.8]);
key = nirs4all.save_workspace_calibrated_result(kept, calibration, 'name', 'first', 'metadata', struct('site', 'north'));
% A path is read at its latest state, and an object at its own.
nirs4all.workspace(kept.path, 'save_recipe', 'recipe_id', 'other', 'recipe', struct('pipeline', {ridge(1)}));
refused(@() nirs4all.save_workspace_calibrated_result(kept, calibration), 'revision');
kept = kept.path;
assert(isequaln(rmfield(nirs4all.load_workspace_calibrated_result(kept, key), 'native_json'), rmfield(calibration, 'native_json')));
report = nirs4all.robustness(run, fresh, {struct('kind', 'spectral_offset', 'severity', 1)});
assert(strcmp(nirs4all.save_workspace_robustness_report(kept, report, 'robustness_id', 'offset'), 'offset'));
assert(isequaln(nirs4all.robustness_rows(nirs4all.load_workspace_robustness_report(kept, 'offset')), nirs4all.robustness_rows(report)));
refused(@() nirs4all.load_workspace_robustness_report(kept, 'other'), 'other');

% Intervals follow the calibration, also for the predictions of another model: 1.7 is the 17th of the 20 errors.
truth = X(1:20, 1); calibration = nirs4all.calibrate_predictions(truth, truth + (0.1:0.1:2).', fresh.sample_ids, 'coverages', 0.8);
found = nirs4all.predict_calibrated(calibration, nirs4all.predictions([10; 20], 'sample_ids', {'a', 'b'})); assert(all(abs(found.intervals.upper(:) - [11.7; 21.7]) < 1e-9));
metrics = nirs4all.conformal_metrics(found, [10; 30]); text = nirs4all.internal.toJSON(metrics, true); assert(~isempty(strfind(text, '0.5'))); %#ok<STREMP>
refused(@() nirs4all.conformal_metrics(nirs4all.predictions(1), 1), 'no calibration'); refused(@() nirs4all.predict_calibrated(calibration, [10; 20]), 'nirs4all.predictions');
classes = repmat({'a'; 'b'}, 10, 1); proba = repmat([0.9 0.1; 0.2 0.8], 10, 1);
sets = nirs4all.calibrate_predictions(classes, proba, fresh.sample_ids, 'coverages', 0.8, 'classes', {'a', 'b'});
applied = nirs4all.apply_calibration(sets, proba(1:2, :), {'x', 'y'}); assert(isequal(applied.results(1).sets, logical(eye(2))));
found = nirs4all.predict_calibrated(sets, nirs4all.predictions([], 'sample_ids', {'x', 'y'}, 'probabilities', proba(1:2, :), 'classes', {'a', 'b'})); found = found.class_sets;
assert(isequal(found.sample_ids(:).', {'x', 'y'}) && isequal(found.class(:).', {'a', 'b'}) && isequal(found.coverage(:).', [0.8 0.8]));

% Rows without names are known in their dataset, and a matrix has the names of its metadata.
bare = struct('X', fresh.X, 'y', fresh.y); calibration = nirs4all.calibrate(run, bare, 'coverages', 0.8);
refused(@() nirs4all.predict_calibrated(calibration, nirs4all.predict(run, bare)), '20 samples or units were used to calibrate');
refused(@() nirs4all.predict_calibrated(nirs4all.calibrate_predictions(truth, truth, arrayfun(@(i) sprintf('predict:%d', i), 1:20, 'UniformOutput', false)), nirs4all.predictions(expected.predicted, 'sample_ids', expected.sample_ids)), ...
    '4 samples or units were used to calibrate');
others = nirs4all.predict_calibrated(calibration, nirs4all.predict(run, struct('X', new, 'y', y(1:4))));
assert(numel(nirs4all.internal.cells(nirs4all.conformal_metrics(others, y(1:4)))) == 1);
named = struct('X', new, 'metadata', struct('sample_id', {{'a', 'b', 'c', 'd'}}));
found = nirs4all.predict(run, named); assert(isequal(found.sample_ids(:).', {'a', 'b', 'c', 'd'}));

% Saved results are a folder that opens with its model.
folder = run.save(fullfile(place, 'results')); opened = nirs4all.open_results(folder);
assert(opened.best.score() == run.best.score()); same(opened, new, nirs4all.predict(run, new));

% A chart is numbers or a picture.
assert(isstruct(run.best.chart('measured_predicted')));
picture = run.best.chart('measured_predicted', 'file', fullfile(place, 'o.svg')); assert(~isempty(strfind(fileread(picture), '<svg'))); %#ok<STREMP>
picture = run.models.chart('top_models', 'file', fullfile(place, 'top.svg')); assert(~isempty(strfind(fileread(picture), '<svg'))); %#ok<STREMP>
picture = dir(nirs4all.chart('spectra', 'dataset', data, 'file', fullfile(place, 's.png'))); assert(picture.bytes > 1000);
assert(isstruct(nirs4all.chart('folds', 'dataset', data, 'pipeline', ridge(1), 'random_state', 1)));
refused(@() run.models.chart('no_such_chart'), 'no_such_chart'); refused(@() nirs4all.chart('no_such_chart', 'dataset', data), 'no_such_chart');

% Several sources: the ridge of the sources side by side.
several = @(X, varargin) nirs4all.dataset(struct('nir', X(:, 1:3), 'vis', X(:, 4:5)), varargin{:});
model = nirs4all.run({struct('model', nirs4all.operator('n4m:models.regularized.ridge', 'alpha', 0.1))}, several(X, y), 'save_artifacts', false); found = nirs4all.predict(model, several(new));
again = nirs4all.predict(nirs4all.load_model(nirs4all.export(model, fullfile(place, 'several.n4a'))), several(new)); assert(isequal(again.predicted, found.predicted));
expected = nirs4all.predict(run, new); assert(all(abs(found.predicted - expected.predicted) < 1e-10));
again = nirs4all.predict(nirs4all.retrain(model, several(X, -y)), several(new)); assert(all(abs(again.predicted + found.predicted) < 1e-10));
% A changed file of results is refused, here with one bit of its predictions.
files = [dir(fullfile(folder, '*predictions*')); dir(fullfile(folder, '*', '*predictions*'))]; files = files(~[files.isdir]); assert(~isempty(files));
path = fullfile(files(1).folder, files(1).name); bytes = nirs4all.internal.readBytes(path); middle = floor(numel(bytes) / 2);
bytes(middle) = bitxor(bytes(middle), uint8(1)); nirs4all.internal.writeBytes(path, bytes); refused(@() read_all(folder), '');
disp('workspaces: runs, records, saved results, charts, and several sources.');
end

function projects(place, run, other, new)
space = nirs4all.create_workspace(fullfile(place, 'projects')); first = space.add(run, 'project', 'trial'); second = space.add(other.save(fullfile(place, 'saved-run')));
found = space.results(); assert(isequal(first, {run.best.run}) && numel(found.models) == 2);
rows = space.projects(); assert(rows.n_runs(strcmp(rows.project, 'trial')) == 1);
space.set_project(second, 'season'); space.rename_project('trial', 'field'); rows = space.projects(); assert(isequal(sort(rows.project(:).'), {'field', 'season'}));
found = space.results('project', 'field'); assert(isequal(found.runs.run(:).', first));
assert(space.results('run', second).best.score() == other.best.score() && count(space.results('dataset', 'nothing').runs) == 0);

ids = {'a', 'b', 'c', 'd'}; predicted = run.predict(new, 'sample_ids', ids); space.save_predictions(predicted, 'monday', struct('batch', 3));
assert(count(space.saved_predictions()) == 1); found = space.load_predictions('monday');
assert(isequal(found.predicted, predicted.predicted) && isequal(found.sample_ids(:).', ids)); refused(@() space.load_predictions('tuesday').predicted, 'tuesday');

% The scores stay when the predictions go.
model = run.best.id; space.remove_predictions(first{1}, model, 'dry_run', true); assert(numel(space.results('run', first).best.predictions('cv').predicted) == 30);
space.remove_predictions(first{1}, model); assert(space.results('run', first).best.score('cv.rmse') == run.best.score('cv.rmse'));
refused(@() space.results('run', first).best.predictions('cv').predicted, '');

copy = nirs4all.open_workspace(space.backup(fullfile(place, 'copy'))); assert(count(copy.results().runs) == 2);
empty = nirs4all.create_workspace(fullfile(place, 'empty')); empty.merge(copy); assert(isequal(sort(empty.results().runs.run(:).'), sort([first second])));
assert(~isempty(empty.index())); space.close();
end

function read_all(folder)
results = nirs4all.open_results(folder);
for partition = {'cv', 'train'}, results.best.predictions(partition{1}).predicted; end
end

function n = count(rows), columns = struct2cell(rows); n = size(columns{1}, 1); end

function same(model, X, expected), found = nirs4all.predict(model, X); assert(isequal(found.predicted, expected.predicted)); end

function refused(call, text)
try, call(); catch problem
    assert(strncmp(problem.identifier, 'nirs4all:', 9) && (isempty(text) || ~isempty(strfind(problem.message, text))), problem.message); return %#ok<STREMP>
end
error('expected a refusal: %s', text);
end

function leave(place), nirs4all.set_active_workspace(''); rmdir(place, 's'); end
