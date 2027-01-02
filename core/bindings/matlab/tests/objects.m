function objects()
% Results, models and predictions of a small dataset whose scores are known by hand. Each model gives one column of the
% spectra as it is. The errors of first are 1 and -1 in cross-validation, then 3 and 4 on the two test rows. Those of
% second are 2, then 0 and 1.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(fullfile(here, 'controllers'));
place = tempname(); mkdir(place); cleanup = onCleanup(@() rmdir(place, 's'));
previous = warning('off', 'all'); restore = onCleanup(@() warning(previous));
y = (1:8).'; X = [y + [1 -1 1 -1 1 -1 3 4].', y + [2 2 2 2 2 2 0 1].']; ids = num2cell('abcdefgh');
site = repmat({'north', 'south'}, 1, 4); parts = struct('train', 1:6, 'test', 7:8);
pairs = arrayfun(@(k) struct('fold_id', sprintf('f%d', k), 'train_sample_ids', {ids(setdiff(1:6, 2 * k - [1 0]))}, 'validation_sample_ids', {ids(2 * k - [1 0])}), 1:3);
data = nirs4all.dataset(X, y, 'sample_ids', ids, 'metadata', struct('site', {site}), 'partition', parts, 'folds', pairs, 'name', 'corn');
column = @column_model; choice = struct();
first = column(1); first.name = 'first'; second = column(2); second.name = 'second'; choice.('_or_') = {first, second}; two = {choice};
quiet = {'save_artifacts', false}; result = nirs4all.run(two, data, quiet{:}, 'random_state', 1);

the_results(result);
selections(result, place);
rows_of_predictions(result, place);
metrics(result, two, data, quiet);
beside(result, y, ids);
files(result, column(2), data, X, quiet, place);
models_predict(result, two, data, X, y, quiet, place);
fold_models(data, X, quiet, place);
several_targets(X, y, ids, parts, pairs, quiet);
classes(quiet);
left_out(X, y, ids, quiet);
repeated(quiet);
disp('objects: results, models and predictions have the numbers computed by hand.');
end

function the_results(result)
best = result.best;
assert(strcmp(best.name, 'first') && best.chosen && best.refitted && strcmp(best.dataset, 'corn'));
close(best.score(), 1); close(best.score('cv.rmse'), 1); close(best.score('rmse', 'partition', 'test'), sqrt(12.5));
% The sum of squares around 3.5 is 17.5, and the errors make 6.
close(best.score('cv.r2'), 1 - 6 / 17.5);
close(best.score_on('unit', 'scan').score('test.rmse'), sqrt(12.5));
assert(result.random_state == 1 && count(result.runs) == 1 && count(result.failures) == 0);
assert(isequal(result.datasets.best_name, {'first'}));
checked = result.validate(); assert(checked.valid);
assert(~isempty(strfind(result.text(), 'first')) && ~isempty(strfind(best.text(), 'first')) && ~isempty(strfind(evalc('disp(result)'), 'first'))); %#ok<STREMP>
end

function selections(result, place)
models = result.models; assert(numel(models) == 2 && length(models) == 2);
ranked = models.sort('test_average.rmse').table('columns', {'name', 'test_average.rmse'});
assert(isequal(ranked.name(:).', {'second', 'first'})); close(ranked.('test_average.rmse'), sqrt([0.5; 12.5]));
% The run refits only the model that it chose: the other one has no test.rmse, and the notes say why.
[ranked, notes] = models.sort('test.rmse').table('columns', {'name', 'test.rmse'}); assert(isequal(ranked.name(:).', {'first'})); close(ranked.('test.rmse'), sqrt(12.5));
assert(~isempty(regexp(strjoin(notes, ' '), '`second`.*did not refit.*`test_average\.rmse`', 'once')));
assert(count(result.models.top(5).table()) == 2);
assert(strcmp(models.top(1)(1).name, 'first') && strcmp(models.top(1, 'by', 'test_average.rmse')(1).name, 'second'));
sorted = models.sort('cv.rmse'); names = arrayfun(@(k) sorted(k).name, 1:numel(sorted), 'UniformOutput', false); assert(isequal(names, {'first', 'second'}));
assert(strcmp(sorted(end).name, 'second'));
second = models.filter('name', 'sec*'); assert(numel(second) == 1);
assert(strcmp(models.get(second(1).id).name, 'second') && strcmp(sorted.get(2).name, 'second'));
% Every pair of rows has the same error.
found = second.scores('each', 'fold'); own = strcmp(found.metric, 'rmse') & strcmp(found.partition, 'cv') & ~cellfun(@isempty, found.fold);
close(found.value(own), [2; 2; 2]);
report = second(1).report(); assert(isequal(fieldnames(report).', {'scores', 'partitions'}) && count(report.scores) > 0 && count(report.partitions) > 0);
assert(count(models.folds()) == 6 && count(models.summary('each', 'name')) == 2);
compared = models.compare('reference', result.best.id, 'score', 'cv.rmse');
close(compared.score_model, 2); close(compared.score_reference, 1);
refused(@() models.filter('colour', 'red').table(), 'colour');
file = models.save(fullfile(place, 'models.csv'), 'columns', {'name', 'cv.rmse'}); assert(~isempty(strfind(fileread(file), 'second'))); %#ok<STREMP>
end

function rows_of_predictions(result, place)
tested = result.best.predictions('test');
assert(isequal(tested.sample_ids(:).', {'g', 'h'}) && isequal(double(tested.positions(:).'), [7 8]));
close(tested.measured, [7; 8]); close(tested.predicted, [10; 12]); close(tested.residuals, [3; 4]);
assert(isequal(tested.metadata.site(:).', {'north', 'south'}));
close(tested.filter('sample_ids', 'h').score('rmse'), 4); close(tested.filter('metadata', struct('site', 'north')).score('rmse'), 3);
close(result.models.predictions('partition', 'test', 'predictor', 'average').filter('sample_ids', 'g').predicted, [10; 7]);
assert(count(result.models.predictions('partition', 'test', 'predictor', 'average').table('wide')) == 2);
% Without a refit there is no prediction of the test rows, and the folds do not take its place in silence.
[refits, notes] = result.models.predictions('test').table(); close(refits.predicted, [10; 12]); assert(~isempty(strfind(strjoin(notes, ' '), 'did not refit this model')));
second = result.models.filter('name', 'second'); second = second(1).predictions('test'); refused(@() second.predicted, 'did not refit this model');
assert(isequal(result.best.predictions('partition', 'cv', 'predictor', 'f2').sample_ids(:).', {'c', 'd'}));
lines = strsplit(strtrim(fileread(tested.save(fullfile(place, 'rows.csv')))), newline); assert(numel(lines) == 3);
assert(~isempty(tested.chart('measured_predicted').native_json));
end

function metrics(result, two, data, quiet)
best = result.best; k = 10;
close(best.score(@largest_error, 'partition', 'test'), 4); close(best.predictions('test').score(@largest_error), 4);
close(best.score(@(measured, predicted) k * max(abs(measured - predicted)), 'partition', 'test'), 40);
% The mean error is 3.5.
close(best.score(MeanShift(2), 'partition', 'test'), 7);
% The user sees the error of the function.
refused(@() best.score(@(measured, predicted) error('no water in the tank'), 'partition', 'test'), 'no water in the tank');
% The mean errors in cross-validation are 0 and 2: this metric chooses the other model.
for metric = {@(measured, predicted) mean(predicted - measured), MeanShift()}
    run = nirs4all.run(two, data, quiet{:}, 'selection', struct('metric', {metric{1}}, 'direction', 'maximize'));
    assert(strcmp(run.best.name, 'second')); close(run.best.score(), 2);
end
end

function beside(result, y, ids)
other = nirs4all.predictions(y(1:6) + 0.5, 'sample_ids', ids(1:6));
all_ = result.add(other, 'name', 'laboratory', 'partition', 'cv'); assert(numel(all_.models) == 3);
ranked = all_.models.sort('cv.rmse'); assert(strcmp(ranked(1).name, 'laboratory')); close(ranked(1).score('cv.rmse'), 0.5);
published = result.add([], 'name', 'published', 'scores', {'test.rmse', 0.31});
own = published.models.filter('name', 'published'); close(own(1).score('test.rmse'), 0.31);
% The first results stay as they were.
assert(numel(result.models) == 2);
end

function files(result, second, data, X, quiet, place)
for path = {fullfile(place, 'first'), fullfile(place, 'first.zip')}
    result.save(path{1}); opened = nirs4all.open_results(path{1});
    close(opened.best.score('test.rmse'), sqrt(12.5)); close(opened.predict(X).predicted, X(:, 1));
end
page = fileread(result.save(fullfile(place, 'first.html'))); assert(strncmpi(page, '<!doctype html', 14));
second.name = 'alone'; again = nirs4all.run({second}, data, quiet{:}); both = again.join(result);
assert(count(both.runs) == 2 && numel(both.models) == 3);
close(both.models.top(1, 'by', 'test.rmse')(1).score('test.rmse'), again.best.score('test.rmse'));
again.close(); refused(@() again.runs, 'closed');
% The joined results use the same files.
assert(count(both.datasets) == 1); alone = both.models.filter('name', 'alone'); close(both.models.get(alone(1).id).predict(X).predicted, X(:, 2));
end

function models_predict(result, two, data, X, y, quiet, place)
refitted = nirs4all.run(two, data, quiet{:}, 'refit', struct('top_k', 2)); second = refitted.models.filter('name', 'second');
close(second(1).predict(X(1:3, :)).predicted, X(1:3, 2));
% This model alone, on the same folds.
again = nirs4all.retrain(second(1), data, 'mode', 'model'); assert(numel(again.models) == 1 && strcmp(again.best.name, 'second')); close(again.best.score('cv.rmse'), 2);
second = result.models.filter('name', 'second'); second = second(1); refused(@() second.predict(X), 'second');
paths = {result.best.export(fullfile(place, 'model.n4a')), result.export(fullfile(place, 'results.n4a'), 'contents', 'results'), ...
    nirs4all.export(result.best, fullfile(place, 'scores.n4a'), 'contents', {'model', 'scores'})};
for path = paths
    model = nirs4all.load_model(path{1}); close(model.predict(X).predicted, X(:, 1)); close(model.score('test.rmse'), sqrt(12.5));
end
% Only the second file has the samples of the laboratory.
model = nirs4all.load_model(paths{2}); assert(isequal(model.predictions('test').sample_ids(:).', {'g', 'h'}));
model = nirs4all.load_model(paths{1}); refused(@() model.predictions('test').sample_ids, '');
fresh = arrayfun(@(i) sprintf('new%d', i), 1:8, 'UniformOutput', false);
close(result.predict(nirs4all.dataset(X, y, 'sample_ids', fresh)).score('rmse'), sqrt((6 + 25) / 8));
end

function fold_models(data, X, quiet, place)
run = nirs4all.run({struct('model', nirs4all.operator('mean_line'))}, data, quiet{:}, 'keep_models', 'all');
% The fold f1 learns from 3, 4, 5 and 6.
close(run.predict(X(1:2, :)).predicted, [3.5; 3.5]); close(run.predict(X(1:2, :), 'predictor', 'f1').predicted, [4.5; 4.5]);
close(run.best.predict(X(1:2, :), 'predictor', 'average').predicted, [3.5; 3.5]);
own = load(run.export_model(fullfile(place, 'mean.mat'))); close(own.fitted, 3.5);
own = load(run.best.export_model(fullfile(place, 'fold.mat'), 'fold', 'f1')); close(own.fitted, 4.5);
end

function several_targets(X, y, ids, parts, pairs, quiet)
both = nirs4all.dataset(X, struct('protein', y, 'oil', y), 'sample_ids', ids, 'partition', parts, 'folds', pairs);
run = nirs4all.run({struct('model', nirs4all.operator('same_columns'))}, both, quiet{:}); best = run.best;
close(best.score_on('target', 'protein').score('cv.rmse'), 1); close(best.score_on('target', 'oil').score('cv.rmse'), 2);
tested = best.predictions('test'); close(tested.residuals, [3 0; 4 1]);
assert(isequal(cellfun(@(target) target.name, tested.targets, 'UniformOutput', false), {'protein', 'oil'}));
close(tested.score(@largest_error), 4);
end

function classes(quiet)
% The classes are at 0 and at 10. The last test row is near the other class.
data = nirs4all.dataset([0 10 0 10 0 10 0 0].', {'dry'; 'wet'; 'dry'; 'wet'; 'dry'; 'wet'; 'dry'; 'wet'}, 'partition', struct('train', 1:6, 'test', 7:8));
run = nirs4all.run({struct('split', 'kfold', 'params', struct('n_splits', 3)), struct('model', nirs4all.operator('near_mean'))}, data, quiet{:}); best = run.best;
close(best.score('cv.accuracy'), 1); close(best.score('test.accuracy'), 0.5); assert(isequal(best.classes(:).', {'dry', 'wet'}));
tested = best.predictions('test');
assert(isequal(tested.predicted(:).', {'dry', 'dry'}) && isequal(tested.measured(:).', {'dry', 'wet'}) && isequal(tested.classes(:).', {'dry', 'wet'}));
close(tested.probabilities, [1 0; 1 0]);
% A metric of the user reads the numbers of the classes, and their names beside them.
close(tested.score(@(measured, predicted) sum(measured ~= predicted)), 1);
close(tested.score(@(measured, predicted, info) sum(strcmp(info.class_names{1}(measured + 1), 'wet'))), 1);
end

function repeated(quiet)
% The two scans of each plant are 1 and 3 above its value.
y = [1 1 2 2 3 3 4 4].'; X = y + [1 3 1 3 1 3 1 3].'; ids = num2cell('abcdefgh'); plant = {'p', 'p', 'q', 'q', 'r', 'r', 's', 's'};
halves = struct('fold_id', {'f1', 'f2'}, 'train_sample_ids', {ids(5:8), ids(1:4)}, 'validation_sample_ids', {ids(1:4), ids(5:8)});
data = nirs4all.dataset(X, y, 'sample_ids', ids, 'metadata', struct('plant', {plant}), 'folds', halves, 'repetition', 'plant', 'aggregate', 'plant');
run = nirs4all.run({struct('model', nirs4all.operator('ColumnModel', 'index', 1))}, data, quiet{:}); best = run.best;
scans = best.score_on('unit', 'scan'); close(scans.score('cv.rmse'), sqrt(5)); assert(numel(scans.predictions('cv').predicted) == 8);
for model = {best.score_on('unit', 'sample'), best.average_scans(), best.average_scans('by', 'plant')}
    close(model{1}.score('cv.rmse'), 2); joined = model{1}.predictions('cv');
    close(joined.predicted, [3; 4; 5; 6]); close(joined.n_scans, [2; 2; 2; 2]); assert(numel(joined.sample_ids) == 4);
end
end

function left_out(X, y, ids, quiet)
% The second row is not dry: the run leaves it out, and the chart shows it.
data = nirs4all.dataset(X, y, 'sample_ids', ids, 'metadata', struct('dry', {num2cell(~strcmp(ids, 'b'))}));
run = nirs4all.run({struct('exclude', nirs4all.operator('dry_rows')), column_model(1)}, data, quiet{:});
drawn = nirs4all.chart('exclusion_chart', 'dataset', data, 'results', run); panels = nirs4all.internal.cells(drawn.panels); assert(strncmp(panels{1}.title, '1 of 8 rows removed', 19));
refused(@() nirs4all.chart('exclusion_chart', 'dataset', data), 'the result of a run');
end

function step = column_model(k), step = struct('model', nirs4all.operator('ColumnModel', 'index', k)); end

function n = count(rows)
% The lines of a table.
columns = struct2cell(rows); n = size(columns{1}, 1);
end

function close(found, expected)
found = double(found); assert(isequal(size(found), size(expected)) && all(abs(found(:) - expected(:)) < 1e-9));
end

function refused(call, text)
try, call(); catch problem, assert(isempty(text) || ~isempty(strfind(problem.message, text)), problem.message); return; end %#ok<STREMP>
error('expected a refusal: %s', text);
end
