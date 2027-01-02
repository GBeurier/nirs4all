function functions()
% The functions on the result of a run, against the answers of the Python SDK on the same files:
% conformance/functions, whose derive.py writes them.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(fullfile(here, 'controllers'));
target_tables();
fitted_choices();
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
a = first.models.scores('each', 'fold'); b = again.models.scores('each', 'fold');
for name = {'partition', 'fold', 'unit', 'metric', 'value'}, assert(isequaln(a.(name{1}), b.(name{1}))); end
for partition = {'cv', 'train'}, assert(isequal(first.best.predictions(partition{1}).predicted, again.best.predictions(partition{1}).predicted)); end
% The leaves with one name are one sample.
stored = first.best.score_on('unit', 'sample'); rows = stored.predictions('train'); assert(numel(rows.predicted) == 8);
for joined = {first.best.average_scans(), first.best.average_scans('by', 'leaf')}
    close(joined{1}.score('train.rmse'), stored.score('train.rmse')); close(joined{1}.predictions('train').predicted, rows.predicted);
end

% The results of several recipes: failures, parameters, notices.
runs = nirs4all.run(recipes, nirs4all.dataset(text('train')), quiet{:});
assert(any(~cellfun(@isempty, strfind(runs.failures.message, wanted.failed.error))));
assert(isequal(runs.notices, cellstr(wanted.notices).') && all(ismember(cellstr(wanted.warnings), runs.warnings)));
ranked = runs.models.sort(); top = cells(wanted.top); best = runs.best; assert(numel(ranked) == 2 && strcmp(best.id, ranked(1).id));
close(ranked.table('columns', {'cv.rmse'}).('cv.rmse'), [top{1}.rank_score; top{2}.rank_score]);
variants = ranked.provenance(); assert(isequal(unique(variants.variant, 'stable')(:).', {top{1}.variant_id, top{2}.variant_id}) && strcmp(top{1}.variant_id, wanted.best_variant));
for k = 1:2
    one = ranked(k); params = orderfields(rmfield(top{k}.params, 'method_id')); tested = one.predictions('cv');
    assert(strcmp(one.name, top{k}.model_name) && ~isempty(strfind(one.operator, top{k}.params.method_id)) && isequal(orderfields(one.params), params));
    assert(numel(tested.predicted) == numel(tested.sample_ids) && ~isempty(tested.predicted));
end
found = best.predictions('partition', 'cv', 'predictor', 'average'); assert(strcmp(found.partition, 'cv'));
assert(isempty(best.classes) && ~isempty(runs.models.report()));
% One of the two recipes fails: only the check of the choices says so.
state = runs.validate(); checks = [cells(state.checks){:}]; assert(~state.valid && isequal({checks(~[checks.valid]).name}, {'choice'}));
assert(checks(strcmp({checks.name}, 'choice')).count == 1);

% Each final model predicts, and its file predicts the same.
second = ranked(2); assert(runs.random_state == wanted.seed);
predicts(runs, text('new'), wanted.predict.best);
for case_ = {{second, 'second'}, {best, 'best'}}
    [model, name] = case_{1}{:}; expected = wanted.predict.(name); predicts(model, text('new'), expected);
    file = nirs4all.export(model, fullfile(place, [name '.n4a'])); fid = fopen(file, 'rb'); bytes = fread(fid, Inf, '*uint8'); fclose(fid);
    for source = {file, bytes, nirs4all.load_model(file)}, predicts(source{1}, text('new'), expected); end
end
% The run keeps the final models alone.
refused(@() nirs4all.predict(best, text('new'), 'predictor', 'fold0'), 'keep_models');
runs.save(fullfile(place, 'results')); predicts(nirs4all.open_results(fullfile(place, 'results')), text('new'), wanted.predict.best);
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
steps = best.steps; assert(strcmp(steps{1}.name, 'standard_scale')); [X, ids] = matrixOf(text('new'));
[rows, ~, used] = matrixOf(text('train')); rows = rows(used, :); scaled = (X - mean(rows, 1)) ./ std(rows, 1, 1);
for model = {best, file, moved}
    for step = {'', 'standard_scale'}
        tables = nirs4all.transform(model{1}, X, step{1}, 'sample_ids', ids); close(tables{1}.values, scaled); assert(isequal(tables{1}.sample_ids(:), ids(:)));
    end
end
tables = nirs4all.transform(best, X, 'standard_scale'); tables = nirs4all.transform(best, X, tables{1}.node); close(tables{1}.values, scaled);
both = runs.models.compare('reference', best.id, 'score', 'cv.rmse'); close(both.difference, top{2}.rank_score - top{1}.rank_score);
parts = runs.models.summary('each', 'name', 'scores', 'cv.rmse'); assert(isequal(double(parts.n), 2));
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
    % The groups come from the metadata of the new rows.
    if ischar(given{1}), found = nirs4all.predict(full, text('new')); else, found = nirs4all.predict(best, text('new')); end
    assert(isequal(found.metadata.site(:), cellstr(site)(:))); found = nirs4all.predict_calibrated(given{1}, found);
    close(found.intervals.lower, [cell_.lower]); close(found.intervals.upper, [cell_.upper]);
end
report = nirs4all.robustness(best, text('new'), cases.scenarios, 'slice_by', wanted.robustness.options.slice_by);
close(rmse(report.reference), wanted.robustness.reference);
changes = cells(report.scenarios); close(cellfun(@rmse, changes(:)), wanted.robustness.scenarios(:));
parts = cells(changes{1}.slices); close(rmse(parts{1}), wanted.robustness.slice);
assert(numel(nirs4all.robustness_rows(report)) > 2);
scenarios = cells(cases.scenarios); changed = nirs4all.change_spectra({text('new'), text('calibration')}, scenarios{2});
for k = 1:2
    if iscell(wanted.changed), expected = wanted.changed{k}; else, expected = squeeze(wanted.changed(k, :, :)); end
    close(nirs4all.x(changed{k}), expected);
end
points = struct('sample_ids', {cellstr(cases.outside.points.sample_ids)}, 'values', cases.outside.points.values);
alone = nirs4all.robustness_report(text('new'), struct('points', points), {struct('points', points, 'scenario', scenarios{1})});
close(rmse(alone.reference), wanted.report.reference);

% A run keeps its checkpoint and its workspace, whatever the number of workers.
train = @() nirs4all.run(recipes{1}, nirs4all.dataset(text('train')), 'n_jobs', 2, 'checkpoint', fullfile(place, 'folds.jsonl'), 'workspace_path', fullfile(place, 'ws'));
train(); model = train();
assert(~isempty(strfind(strjoin(model.notices, ' '), 'folds.jsonl'))); %#ok<STREMP>
close(model.best.score(), top{1}.rank_score);

% A recipe gives its variants, and its language its words.
page = nirs4all.expand_recipe(part(all_, 'expand')); expected = cells(wanted.expanded); variants = cells(page.variants);
assert(numel(variants) == 2 && isequal(variants{2}.value, expected{2}));
assert(numel(nirs4all.generate_variants(part(all_, 'expand'))) == 2);
words = nirs4all.get_keyword_registry(); assert(all(ismember({'pipeline', '_or_', 'finetune_params'}, {words.name})));

% A recipe in cells, a session, and what the user must change.
rng_ = reshape(sin((1:120) .^ 1.5), 24, 5); y = rng_ * [2; -1; 0.5; 0; 0];
steps = {nirs4all.operator('n4m:preprocessing.scaling.standard_scale'), struct('model', nirs4all.operator('n4m:models.regularized.ridge', 'alpha', 0.1))};
session = nirs4all.session(steps, 'random_state', 3, quiet{:}); session.run(struct('X', rng_, 'y', y));
found = nirs4all.predict(session, rng_(1:3, :)); close(found.predicted, y(1:3), 0.1);
saved = nirs4all.load_session(nirs4all.export(session, fullfile(place, 'session'))); again = nirs4all.predict(saved, rng_(1:3, :));
assert(isequal(again.predicted, found.predicted));
refused(@() nirs4all.run(steps, struct('X', rng_, 'y', y), 'njobs', 2), 'n_jobs');
refused(@() nirs4all.run({struct('model', @sin)}, struct('X', rng_, 'y', y)), 'octave:');
refused(@() nirs4all.predict(session, rng_(1:3, 1:4)), '4');
assert(isstruct(nirs4all.command('methods-manifest', struct('methods_library', getenv('N4M_LIBRARY_PATH')))));
audit();
columns_of_the_training({best, file, text('train')}, text('wide'), wanted.columns_from_zero);
cut_target(quiet);
fprintf('functions: results, models, files, transfers, intervals and robustness have the numbers of Python.\n');
end

function columns_of_the_training(trained, wide, from_zero)
% They are found in a wider table, in another order.
cells = @nirs4all.internal.cells;
for model = trained
    columns = nirs4all.training_columns(model{1}, wide); columns = cells(columns);
    assert(numel(columns) == 1 && isequal(columns{1}(:), from_zero(:) + 1));
end
end

function cut_target(quiet)
% A model that cuts its target at 10 and 20 cuts the measured values too: a value on a point goes up, and a missing one stays missing.
cut = struct('y_processing', nirs4all.operator('n4m:preprocessing.resampling.range_discretizer', 'edges', [10 20]));
data = struct('X', reshape(sin(1:24), 12, 2), 'y', repmat([5; 15; 30], 4, 1));
run = nirs4all.run({struct('split', 'kfold', 'params', struct('n_splits', 3)), cut, struct('model', nirs4all.operator('first_value'))}, data, quiet{:});
measured = run.predict(data.X(1:4, :)).with_measured([5; 10; NaN; 30]); classes = measured.measured; if iscell(classes), classes = str2double(classes); end
assert(isequaln(double(classes(:)), [0; 1; NaN; 2]));
% Three rows with a value have the class of the first training row, 0: one of them is right.
close(measured.score('accuracy'), 1 / 3);
end

function predicts(model, data, expected)
found = nirs4all.predict(model, data); close(found.predicted, expected);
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
