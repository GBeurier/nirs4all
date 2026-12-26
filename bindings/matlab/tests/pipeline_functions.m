function pipeline_functions()
% The functions on the result of a run, against the answers of the Python binding of Core on the
% same files: conformance/functions, whose derive.py writes them.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
data = fullfile(here, '..', '..', '..', 'conformance', 'functions');
text = @(name) fileread(fullfile(data, [name '.json']));
cases = jsondecode(text('cases')); wanted = cases.expected;
exact = jsondecode(text('cases'), 'makeValidName', false); radii = exact.expected.calibrate.radii;
[~, page] = nirs4all.expandRecipe(member(text('cases'), 'expand'));
recipes = {member(text('cases'), 'search'), member(text('cases'), 'failing')};
[X, ids] = matrixOf(text('new'));
place = tempname(); mkdir(place); cleanup = onCleanup(@() rmdir(place, 's')); %#ok<NASGU>
warning('off', 'nirs4all:Pipeline'); warning('off', 'nirs4all:NativeWorkflow'); warning('off', 'Octave:language-extension');

% The results of several recipes: failures, parameters, notices.
runs = nirs4all.runPipelines({struct('dataset', text('train'))}, recipes);
assert(runs.failed.pipeline == 1 && runs.failed.dataset == 0 && strcmp(runs.failed.error, wanted.failed.error));
assert(isequal(runs.warnings, cellstr(wanted.warnings)));
notes = nirs4all.pipelineResults(runs, 'notes');
assert(isequal(notes.notices, cellstr(wanted.notices)) && isequal(notes.warnings, cellstr(wanted.warnings)));
rows = nirs4all.pipelineResults(runs, 'top');
top = nirs4all.asCells(wanted.top);
for k = 1:2
    close(rows{k}.rank_score, top{k}.rank_score);
    assert(strcmp(rows{k}.variant_id, top{k}.variant_id) && isequal(rows{k}.params, top{k}.params));
    assert(numel(rows{k}.y_pred) == numel(rows{k}.sample_ids));
end
assert(isempty(nirs4all.pipelineResults(runs, 'classes')));
classes = fileread(fullfile(data, '..', 'scenarios', 'data', 'native_spectra_text_classes.json'));
recipe = ['{"schema":"dag-ml.pipeline-dsl.v1","dsl":{"id":"classes","pipeline":[{"model":' ...
    '{"class":"n4m:models.classification.pls_logistic","params":{"n_components":1}}}]}}'];
classified = nirs4all.runPipelines({struct('dataset', classes)}, {recipe});
found = nirs4all.pipelineResults(classified, 'classes'); names = jsondecode(classes); names = names.dataset.y.values;
assert(isequal(sort(found(:)), unique(names(:))));
result = nirs4all.pipelineResults(runs, 'best');
assert(strcmp(result.final.variant_id, wanted.best_variant));
picked = nirs4all.pipelineResults(runs, 'query', struct('filters', struct('partition', 'val', 'fold_id', 'avg')));
assert(strcmp(picked{1}.partition, 'val'));

% Each final model predicts; its record and its archive predict the same.
best = nirs4all.pipelineModel(runs, rows{1}); second = nirs4all.pipelineModel(runs, rows{2});
whole = nirs4all.pipelineModel(runs, runs.runIds{1});
assert(strcmp(whole.outcome.selected_variant_id, wanted.best_variant));
overall = nirs4all.pipelineModel(runs); assert(overall.run.random_state.seed == wanted.seed);
close(values(best.predict(X, 'sampleIds', ids)), wanted.predict.best);
close(values(second.predict([], 'dataset', text('new'))), wanted.predict.second);
for suffix = {'.json', '.n4a'}
    file = best.export(fullfile(place, ['model' suffix{1}]));
    loaded = nirs4all.NativePipeline.load(file);
    close(values(loaded.predict([], 'dataset', text('new'))), wanted.predict.best);
end
assert(isa(nirs4all.loadModel(file), 'nirs4all.NativePipeline'));
for model = {best, file}
    explained = nirs4all.pipelineExplain(model{1}, X, struct('method', 'linear'), 'sampleIds', ids);
    assert(isequal(size(squeeze(explained.attributions)), size(wanted.explain)));
    close(squeeze(explained.attributions), wanted.explain);
end
nirs4all.pipelineSave(best, fullfile(place, 'saved'));
assert(exist(fullfile(place, 'saved', 'experiment.json'), 'file') == 2);

% A transfer keeps the fitted steps, and a model of one fit is read from its file.
moved = nirs4all.transfer(best, text('calibration'));

% New rows after the only step, which scales with the training rows.
steps = nirs4all.pipelineResults(best, 'steps'); assert(strcmp(steps{1}.name, 'standard_scale'));
fit = jsondecode(text('train')); rows = fit.dataset.sources(1).array.values;
if isfield(fit.dataset, 'partitions') && ~isempty(fit.dataset.partitions)
    rows = rows(strcmp(fit.dataset.partitions.values, 'train'), :);
end
scaled = (X - mean(rows, 1)) ./ std(rows, 1, 1);
for model = {best, file, moved}
    for step = {'', 'standard_scale', steps{1}.node}
        tables = nirs4all.pipelineTransform(model{1}, X, step{1}, 'sampleIds', ids);
        close(tables{1}.values, scaled); assert(isequal(tables{1}.sample_ids(:), ids(:)));
    end
end
close(values(moved.predict([], 'dataset', text('new'))), wanted.transfer);
other = nirs4all.transfer(file, text('calibration'), cases.new_model);
stored = nirs4all.loadModel(other.export(fullfile(place, 'fit.n4a')));
assert(isa(stored, 'nirs4all.FittedModel'));
close(values(stored.predict(X, 'sampleIds', ids)), wanted.transfer_new_model);
again = moved.retrain(text('train'));
close(values(again.predict([], 'dataset', text('new'))), wanted.retrain_fit);
write(fullfile(place, 'other.n4a'), 'another file');
assert(isempty(nirs4all.loadModel(fullfile(place, 'other.n4a'))));
assert(nirs4all.trainedOn(best, text('train')) && ~nirs4all.trainedOn(best, text('calibration')));
for trained = {best, text('train')}
    columns = nirs4all.trainingColumns(text('wide'), trained{1});
    assert(numel(columns) == 1 && isequal(columns{1}, wanted.columns_from_zero(:).' + 1));
end

% Intervals and robustness.
options = wanted.calibrate.options;
calibration = nirs4all.calibratePipeline(best, text('calibration'), options);
record = jsondecode(calibration.native_json, 'makeValidName', false);
sites = fieldnames(radii);
for k = 1:numel(sites), close(record.calibrators.(sites{k}).radii(1).value, radii.(sites{k})); end
[~, native] = nirs4all.predictIntervals(best, text('new'), calibration);
level = jsondecode(native); level = level.results(1);
bounds(level.cells, wanted.intervals.cells);
full = fullfile(place, 'calibrated.n4a');
nirs4all.calibratePipeline(file, text('calibration'), options, 'archive', full);
both = nirs4all.predictIntervals(full, text('new')); bounds(both.results(1).cells, wanted.intervals.cells);
refused(@() nirs4all.calibratePipeline(best, text('calibration'), options, 'archive', full), 'with export');
report = nirs4all.pipelineRobustness(best, text('new'), member(text('cases'), 'scenarios'), 'sliceBy', wanted.robustness.options.slice_by);
close(rmse(report.reference), wanted.robustness.reference);
changes = nirs4all.asCells(report.scenarios);
close(cellfun(@rmse, changes(:)), wanted.robustness.scenarios(:));
parts = nirs4all.asCells(changes{1}.slices); close(rmse(parts{1}), wanted.robustness.slice);
scenarios = nirs4all.asCells(cases.scenarios);
changed = nirs4all.changeSpectra({text('new'), text('calibration')}, scenarios{2});
for k = 1:2
    expected = wanted.changed; if iscell(expected), expected = expected{k}; else, expected = squeeze(expected(k, :, :)); end
    close(matrixOf(changed{k}), expected);
end
best.predict([], 'dataset', changed{1});
points = struct('sample_ids', {cellstr(cases.outside.points.sample_ids)}, 'values', cases.outside.points.values);
alone = nirs4all.robustnessReport(text('new'), struct('points', points), {struct('points', points, 'scenario', scenarios{1})});
close(rmse(alone.reference), wanted.report.reference);

% Every digit of a matrix goes to Core and comes back.
digits = [1 / 3, 1 + 2^-52, 2^-60, pi * 1e-300];
rows = nirs4all.matrixJSON(repmat(digits, 5, 1)); given = text('new');
[from, to] = regexp(given, '"values":\s*\[\s*\[.*?\]\s*\]', 'start', 'end', 'once');
given = [given(1:from-1) '"values":' rows given(to+1:end)];
back = nirs4all.changeSpectra({given}, struct('kind', 'spectral_offset', 'severity', 0));
exact = nirs4all.fromNativeJSON(back{1});
assert(isequal(exact.dataset.sources(1).array.values, repmat(digits, 5, 1)));

% A run keeps its checkpoint and its workspace, whatever the number of workers.
folds = fullfile(place, 'folds.jsonl');
train = @() nirs4all.runPipeline(text('train'), recipes{1}, 'nJobs', 2, 'checkpoint', folds, 'workspace', fullfile(place, 'ws'));
train(); model = train();
assert(~isempty(strfind(strjoin(cellstr(model.run.notices).', ' '), 'folds.jsonl'))); %#ok<STREMP>
rows = nirs4all.pipelineResults(model); close(rows{1}.rank_score, top{1}.rank_score);

% A recipe gives its variants, and its language its words.
page = jsondecode(page); expected = wanted.expanded; if ~iscell(expected), expected = num2cell(expected); end
variants = nirs4all.asCells(page.variants);
assert(numel(variants) == 2 && isequal(variants{2}.value, expected{2}));
words = nirs4all.recipeKeywords(); names = {words.name};
assert(all(ismember({'pipeline', '_or_', 'finetune_params'}, names)));
fprintf('pipeline_functions: results, models, files, transfers, intervals and robustness have the numbers of Python.\n');
end

function text = member(document, name)
% JSON text of the first member NAME, a list or an object.
from = regexp(document, ['"' name '":\s*[\[{]'], 'end', 'once');
plain = regexprep(document, '\\.', '__'); plain(mod(cumsum(plain == '"'), 2) == 1) = ' ';
depth = cumsum(ismember(plain(from:end), '[{') - ismember(plain(from:end), ']}'));
text = document(from:from + find(depth == 0, 1) - 1);
end

function [X, ids] = matrixOf(text)
record = nirs4all.fromNativeJSON(text); X = record.dataset.sources(1).array.values;
ids = cellstr(record.dataset.sample_ids);
end

function result = values(prediction)
block = prediction.outputs(1).predictions(1); result = block.values(:);
end

function value = rmse(item)
value = item.metrics(1).metrics.rmse;
end

function bounds(cells, expected)
cells = [cells.lower; cells.upper]; expected = [expected.lower; expected.upper]; close(cells, expected);
end

function close(found, expected)
assert(numel(found) == numel(expected));
assert(all(abs(found(:) - expected(:)) <= 1e-9 * max(1, abs(expected(:)))));
end

function write(path, text)
file = fopen(path, 'wb'); fwrite(file, text); fclose(file);
end

function refused(call, text)
try, call(); catch problem, assert(~isempty(strfind(problem.message, text)), problem.message); return; end %#ok<STREMP>
error('expected a refusal: %s', text);
end
