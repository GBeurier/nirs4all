function functions()
% The functions on the result of a run, against the answers of the Python SDK on the same files:
% conformance/functions, whose derive.py writes them.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
target_tables();
fitted_choices();
scores = nirs4all.diagnostics(struct('task','classification','truth',{{'a','b'}}, ...
    'predicted',[.5,.5],'prediction_kind','probabilities'));
assert(isscalar(scores.roc_auc) && isnumeric(scores.roc_auc));
data = fullfile(here, '..', '..', '..', 'conformance', 'functions');
text = @(name) fileread(fullfile(data, [name '.json'])); part = @nirs4all.internal.member; cells = @nirs4all.internal.cells;
all_ = text('cases'); cases = jsondecode(all_); wanted = cases.expected;
exact = jsondecode(all_, 'makeValidName', false); radii = exact.expected.calibrate.radii;
recipes = {part(part(all_, 'recipes'), 'search'), part(part(all_, 'recipes'), 'failing')};
place = tempname(); mkdir(place); cleanup = onCleanup(@() rmdir(place, 's')); %#ok<NASGU>
previous = warning('off', 'all'); restore = onCleanup(@() warning(previous)); %#ok<NASGU>
quiet = {'save_artifacts', false, 'save_charts', false};

% A full retraining keeps the predictions and scores by sample.
y = repelem((0:7).', 2);
leaf = arrayfun(@num2str, y, 'UniformOutput', false);
scans = nirs4all.dataset(reshape(1:32, 16, 2), y, 'metadata', struct('leaf', {leaf}), 'repetition', 'leaf', 'aggregate', 'leaf');
first = nirs4all.run({struct('model', 'n4m:models.regularized.ridge')}, scans, 'random_state', 7, quiet{:});
again = nirs4all.retrain(first, scans, 'random_state', 7);
a = nirs4all.results(first, 'query'); b = nirs4all.results(again, 'query');
rank = {'top', 'partition', 'train', 'scope', 'refit'};
stored = nirs4all.results(first, rank{:}, 'aggregated', true);
assert(numel(stored{1}.y_pred) == 8);
for by = {true, 'leaf'}
    joined = nirs4all.results(first, rank{:}, 'by_repetition', by{1});
    close(joined{1}.rank_score, stored{1}.rank_score);
    close(joined{1}.y_pred, stored{1}.y_pred);
end
assert(numel(a) == numel(b));
for k = 1:numel(a)
    for key = {'partition', 'fold_id', 'scores', 'y_pred'}, assert(isequaln(a{k}.(key{1}), b{k}.(key{1}))); end
end

% The results of several recipes: failures, parameters, notices.
runs = nirs4all.run(recipes, nirs4all.dataset(text('train')), quiet{:});
assert(runs.failed.pipeline == 1 && runs.failed.dataset == 0 && strcmp(runs.failed.error, wanted.failed.error));
notes = nirs4all.results(runs, 'notes');
assert(isequal(cells(notes.notices), cellstr(wanted.notices).') && isequal(cells(notes.warnings), cellstr(wanted.warnings).'));
rows = nirs4all.results(runs); top = cells(wanted.top);
for k = 1:2
    close(rows{k}.rank_score, top{k}.rank_score);
    assert(strcmp(rows{k}.variant_id, top{k}.variant_id) && isequal(rows{k}.params, top{k}.params) && numel(rows{k}.y_pred) == numel(rows{k}.sample_ids));
end
best = nirs4all.results(runs, 'best'); assert(strcmp(best.final.variant_id, wanted.best_variant));
found = nirs4all.results(runs, 'query', 'filters', struct('partition', 'val', 'fold_id', 'avg')); assert(strcmp(found{1}.partition, 'val'));
state = nirs4all.results(runs, 'validate'); assert(isempty(nirs4all.results(runs, 'classes')) && ~isempty(nirs4all.results(runs, 'report')) && state.valid);

% Each final model predicts; its record and its archive predict the same.
best = nirs4all.model(runs, rows{1}); second = nirs4all.model(runs, rows{2}); overall = nirs4all.model(runs);
assert(overall.run.random_state.seed == wanted.seed && strcmp(overall.outcome.selected_variant_id, wanted.best_variant));
predicts(runs, text('new'), wanted.predict.best);
archive = nirs4all.export(runs, fullfile(place, 'run.n4a'));
fid = fopen(archive, 'rb'); bytes = fread(fid, Inf, '*uint8'); fclose(fid);
for source = {archive, bytes}
    predicts(nirs4all.model(source{1}, rows{2}), text('new'), wanted.predict.second);
end
predicts(best, text('new'), wanted.predict.best); predicts(second, text('new'), wanted.predict.second);
fold = nirs4all.results(runs, 'query', 'filters', struct('partition', 'val', 'fold_id', 'fold0')); told = '';
try, nirs4all.model(runs, fold{1}); catch refusal, told = refusal.message; end
assert(~isempty(strfind(told, 'no model of a single fold')));
for suffix = {'.json', '.n4a'}
    file = nirs4all.export(best, fullfile(place, ['model' suffix{1}])); predicts(nirs4all.load_model(file), text('new'), wanted.predict.best);
end
for model = {best, file}
    explained = nirs4all.explain(model{1}, text('new'), 'method', 'linear'); close(squeeze(explained.attributions), wanted.explain);
end

% A transfer keeps the fitted steps, and a model of one fit is read from its file.
moved = nirs4all.retrain(best, text('calibration'), 'mode', 'transfer'); predicts(moved, text('new'), wanted.transfer);
other = nirs4all.retrain(file, text('calibration'), 'mode', 'transfer', 'new_model', cases.new_model);
predicts(nirs4all.load_model(nirs4all.export(other, fullfile(place, 'fit'))), text('new'), wanted.transfer_new_model);
predicts(nirs4all.retrain(moved, text('train')), text('new'), wanted.retrain_fit);
assert(nirs4all.trained_on(best, text('train')) && ~nirs4all.trained_on(best, text('calibration')));

% New rows after the only step, which scales with the training rows.
steps = nirs4all.results(best, 'steps'); assert(strcmp(steps{1}.name, 'standard_scale')); [X, ids] = matrixOf(text('new'));
[rows, ~, used] = matrixOf(text('train')); rows = rows(used, :); scaled = (X - mean(rows, 1)) ./ std(rows, 1, 1);
for model = {best, file, moved}
    for step = {'', 'standard_scale'}
        tables = nirs4all.transform(model{1}, X, step{1}, 'sample_ids', ids); close(tables{1}.values, scaled); assert(isequal(tables{1}.sample_ids(:), ids(:)));
    end
end
tables = nirs4all.transform(best, X, steps{1}.node); close(tables{1}.values, scaled);
both = nirs4all.results(runs, 'compare', 'rows', {struct('variant_id', top{1}.variant_id), struct('variant_id', top{2}.variant_id)});
assert(~isempty(both) && isfield(both{1}, 'difference')); parts = nirs4all.results(runs, 'summary', 'by', 'model_name', 'metrics', 'rmse'); assert(parts{1}.count > 1);
told = nirs4all.expand_recipe('[{"model":"ridge","alpha":{"_or_":[1,2]}}]', 'changes', true);
assert(isequal(cells(told.first), {'ridge(alpha=1)'}) && strcmp(cells(told.variants(2).changes){1}, 'step 1 (ridge): alpha 2, was 1'));
pls = @(n) struct('model', nirs4all.operator('n4m:models.pls.pls_regression', 'n_components', n)); snv = nirs4all.operator('n4m:preprocessing.scatter.snv');
said = nirs4all.pipeline_columns({snv, pls(3)}, 200000); assert(isempty(said.refusal) && isequal(said.steps{1}.gives, struct('form', 'exact', 'columns', 200000)));
assert(isequal(said.steps{2}.gives, struct('form', 'unknown')));
for width = {2.5, struct('nir', 2.5), 0}
    try, nirs4all.pipeline_columns({snv, pls(3)}, width{1}); failed = ''; catch failure, failed = failure.message; end
    assert(~isempty(strfind(failed, 'is a number of columns'))); %#ok<STREMP>
end
said = nirs4all.pipeline_columns({snv, pls(50)}, text('train')); short_ = 'receives 4 columns, and n_components upper bound is 4; got 50';
assert(~isempty(strfind(said.refusal, short_))); %#ok<STREMP>
try, nirs4all.run({snv, pls(50)}, text('train'), quiet{:}); failed = ''; catch failure, failed = failure.message; end
assert(~isempty(strfind(failed, short_))); %#ok<STREMP>
cut = nirs4all.scoring_targets(struct('native_json', '{"cut_points":[[10,20]]}'), [5; 10; NaN; 30], [true; true; true; false]);
assert(isequaln(cut.values, [0; 1; NaN; NaN]) && isequal(cut.validity_mask, [true; true; false; false]) && strcmp(cut.task_type, 'multiclass_classification'));
named = struct('native_json', '{"cut_points":[[11],[189]],"cut_targets":["low","high"]}');
mask = struct('low', [true; false], 'high', [false; true]);
cut = nirs4all.scoring_targets(named, struct('high', [190; 188], 'low', [10; 12]), mask);
assert(isequaln(cut.values, [NaN 0; 0 NaN]));
assert(isempty(nirs4all.scoring_targets(struct('native_json', '{}'), 1)));
for trained = {best, file, text('train')}
    columns = nirs4all.training_columns(trained{1}, text('wide')); columns = cells(columns);
    assert(numel(columns) == 1 && isequal(columns{1}(:), wanted.columns_from_zero(:) + 1));
end

% Intervals and robustness.
options = {'coverages', wanted.calibrate.options.coverages, 'group_by', wanted.calibrate.options.group_by};
calibration = nirs4all.calibrate(best, text('calibration'), options{:});
record = jsondecode(nirs4all.native_json(calibration), 'makeValidName', false);
for site = fieldnames(radii).', close(record.calibrators.(site{1}).radii(1).value, radii.(site{1})); end
% The repeated scans of a dataset are one unit.
repeated = nirs4all.calibrate(best, nirs4all.dataset(text('calibration'), [], 'repetition', 'site'), 'small_sample_policy', 'unbounded');
assert(strcmp(repeated.options.unit, 'site'));
full = fullfile(place, 'calibrated.n4a'); nirs4all.calibrate(file, text('calibration'), options{:}, 'archive', full);
cell_ = wanted.intervals.cells; site = metadata(text('new'), 'site');
for given = {calibration, full}
    if ischar(given{1}), found = nirs4all.predict(full, text('new')); else, found = nirs4all.predict(best, text('new')); end
    found = nirs4all.predict_calibrated(given{1}, found, 'groups', struct('site', {site}));
    close(found.intervals(1).lower, [cell_.lower]); close(found.intervals(1).upper, [cell_.upper]);
end
report = nirs4all.robustness(best, text('new'), cases.scenarios, 'slice_by', wanted.robustness.options.slice_by);
close(rmse(report.reference), wanted.robustness.reference);
changes = cells(report.scenarios); close(cellfun(@rmse, changes(:)), wanted.robustness.scenarios(:));
parts = cells(changes{1}.slices); close(rmse(parts{1}), wanted.robustness.slice);
assert(numel(nirs4all.robustness_rows(report)) > 2);
scenarios = cells(cases.scenarios); changed = nirs4all.change_spectra({text('new'), text('calibration')}, scenarios{2});
for k = 1:2
    if iscell(wanted.changed), expected = wanted.changed{k}; else, expected = squeeze(wanted.changed(k, :, :)); end
    record = nirs4all.internal.fromJSON(changed{k}); close(record.dataset.sources(1).array.values, expected);
end
points = struct('sample_ids', {cellstr(cases.outside.points.sample_ids)}, 'values', cases.outside.points.values);
alone = nirs4all.robustness_report(text('new'), struct('points', points), {struct('points', points, 'scenario', scenarios{1})});
close(rmse(alone.reference), wanted.report.reference);

% A run keeps its checkpoint and its workspace, whatever the number of workers.
train = @() nirs4all.run(recipes{1}, nirs4all.dataset(text('train')), 'n_jobs', 2, 'checkpoint', fullfile(place, 'folds.jsonl'), 'workspace_path', fullfile(place, 'ws'));
train(); model = train();
assert(~isempty(strfind(strjoin(cellstr(model.run.notices).', ' '), 'folds.jsonl'))); %#ok<STREMP>
rows = nirs4all.results(model); close(rows{1}.rank_score, top{1}.rank_score);

% A recipe gives its variants, and its language its words.
page = nirs4all.expand_recipe(part(all_, 'expand')); expected = cells(wanted.expanded); variants = cells(page.variants);
assert(numel(variants) == 2 && isequal(variants{2}.value, expected{2}));
assert(numel(nirs4all.generate_variants(part(all_, 'expand'))) == 2);
words = nirs4all.get_keyword_registry(); assert(all(ismember({'pipeline', '_or_', 'finetune_params'}, {words.name})));

% A recipe in cells, a session, and what the user must change.
rng_ = reshape(sin((1:120) .^ 1.5), 24, 5); y = rng_ * [2; -1; 0.5; 0; 0];
steps = {nirs4all.operator('n4m:preprocessing.scaling.standard_scale'), struct('model', nirs4all.operator('n4m:models.regularized.ridge', 'alpha', 0.1))};
session = nirs4all.session(steps, 'random_state', 3, quiet{:}); session.run(struct('X', rng_, 'y', y));
found = nirs4all.predict(session, rng_(1:3, :)); close(found.y_pred, y(1:3), 0.1);
saved = nirs4all.load_session(nirs4all.export(session, fullfile(place, 'session'))); again = nirs4all.predict(saved, rng_(1:3, :));
assert(isequal(again.y_pred, found.y_pred));
refused(@() nirs4all.run(steps, struct('X', rng_, 'y', y), 'njobs', 2), 'n_jobs');
refused(@() nirs4all.run({struct('model', @sin)}, struct('X', rng_, 'y', y)), 'octave:');
refused(@() nirs4all.predict(session, rng_(1:3, 1:4)), '4');
assert(isstruct(nirs4all.command('methods-manifest', struct('methods_library', getenv('N4M_LIBRARY_PATH')))));
audit();
fprintf('functions: results, models, files, transfers, intervals and robustness have the numbers of Python.\n');
end

function predicts(model, data, expected)
found = nirs4all.predict(model, data); close(found.y_pred, expected);
end

function [X, ids, train] = matrixOf(text)
record = jsondecode(text); X = record.dataset.sources(1).array.values; ids = cellstr(record.dataset.sample_ids); train = true(size(X, 1), 1);
if isfield(record.dataset, 'partitions') && ~isempty(record.dataset.partitions), train = strcmp(record.dataset.partitions.values, 'train'); end
end

function values = metadata(text, name)
record = jsondecode(text); values = record.dataset.metadata.(name); if isstruct(values), values = values.values; end
end

function value = rmse(item), value = item.metrics(1).metrics.rmse; end

function close(found, expected, relative)
if nargin < 3, relative = 1e-9; end
assert(numel(found) == numel(expected)); assert(all(abs(found(:) - expected(:)) <= relative * max(1, abs(expected(:)))));
end

function refused(call, text)
try, call(); catch problem, assert(~isempty(strfind(problem.message, text)), problem.message); return; end %#ok<STREMP>
error('expected a refusal: %s', text);
end
