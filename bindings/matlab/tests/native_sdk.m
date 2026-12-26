% SPDX-License-Identifier: CeCILL-2.1 OR AGPL-3.0-or-later
% Host inputs and results of the public functions against values computed here.
% Requires NIRS4ALL_CORE_CLI and N4M_LIBRARY_PATH.
function native_sdk()
here = fileparts(mfilename('fullpath'));
addpath(fullfile(here, '..')); addpath(here);
directory = tempname(); mkdir(directory);
cleanup = onCleanup(@() rmdir(directory, 's')); %#ok<NASGU>
recordText = fileread(fullfile(here, 'fixtures', 'workflow_dense.json'));
record = nirs4all.fromNativeJSON(recordText); data = record.dataset;
X = data.sources(1).array.values; y = data.y.values; ids = data.sample_ids;

portable_route(X, y, ids, recordText);
native_ridge(X, y, recordText, directory);
metadata_branch(X, recordText);
tuning(X, recordText, directory);
workflow_and_conformal(recordText, directory);
role_operation(X, y, ids);
disp('native_sdk: portable, native, tuning, conformal and role results match values computed in the host.');
end

function portable_route(X, y, ids, recordText)
recipe = @(k) struct('pipeline', {{struct('model', struct('class', 'n4m.PLSRegression', ...
    'params', struct('n_components', k)))}});
dense = struct('X', X, 'y', y);
reference = pls1(X, y, 2);
close(fitted(recipe(2), dense), reference, 1e-10);

% Predictions of an autoscaled PLS do not depend on the unit of X.
close(fitted(recipe(2), struct('X', X * 2^-40, 'y', y)), reference, 1e-10);
close(fitted(recipe(2), struct('X', X * 2^70, 'y', y)), reference, 1e-10);

% One feature: ordinary least squares. y may be a row or a column.
slope = [ones(numel(y), 1) X(:, 3)]; line = slope * (slope \ y(:));
close(fitted(recipe(1), struct('X', X(:, 3), 'y', y)), line, 1e-10);
close(fitted(recipe(1), struct('X', X(:, 3), 'y', y(:).')), line, 1e-10);
flat = struct('X', reshape(X.', [], 1), 'y', y, 'rows', size(X, 1), 'cols', size(X, 2));
close(fitted(recipe(2), flat), reference, 1e-10);

% A loaded definition runs its original document, also after an edit of the display.
definition = nirs4all.loadPipelineDefinition(nirs4all.nativeJSON(recipe(1)));
close(fitted(definition, dense), pls1(X, y, 1), 1e-10);
definition.pipeline{1}.model.params.n_components = 2;
state = warning('off', 'nirs4all:DefinitionEdited');
close(fitted(definition, dense), pls1(X, y, 1), 1e-10);
warning(state);
close(fitted(struct('pipeline', {definition.pipeline}), dense), reference, 1e-10);

% The IO record is accepted as text and as a dataset, with its identities.
recordText = strrep(recordText, '"groups":null', '"groups":null,"target_names":["y"],"task_type":"regression"');
[fromText, nativeJson] = nirs4all.runPortablePipeline(recipe(2), recordText);
fromDataset = nirs4all.runPortablePipeline(recipe(2), nirs4all.dataset(recordText));
assert(isequaln(fromText, fromDataset));
close(fromText.variants{1}.predictions(:), reference, 1e-10);
assert(strcmp(fromText.identities.kind, 'declared') && isequal(fromText.identities.sample_ids(:), ids(:)));

% The owner JSON is complete: arrays of one variant and nulls survive.
assert(~isempty(regexp(nativeJson, '"variants":\s*\[', 'once')));
decoded = nirs4all.fromNativeJSON(nativeJson);
assert(isequaln(decoded.targets, fromText.targets));
assert(isequal(fromText.targets(:), y(:)));   % every bit of the declared targets

refuses(@() nirs4all.runPortablePipeline(recipe(1), struct('X', [NaN; X(2:end, 1)], 'y', y)), 'nirs4all:InvalidDataset');
refuses(@() nirs4all.runPortablePipeline(recipe(1), {X, y}), 'nirs4all:InvalidDataset');
end

function native_ridge(X, y, recordText, directory)
recipe = struct('steps', struct('method_id', 'models.regularized.ridge', 'role', 'regressor', ...
    'params', struct('alpha', 0.75)), 'candidates', struct());
model = nirs4all.runPipeline(recordText, recipe);
model.export(fullfile(directory, 'ridge.json'));
model = nirs4all.NativePipeline.load(fullfile(directory, 'ridge.json'));
unseen = [X([5 2 9], :) * 1.25; -X(1, :)];
names = {'z', 'a', 'm', 'b'};
[outcome, nativeJson] = model.predict(unseen, 'sampleIds', names);
block = outcome.outputs(1).predictions(1);
assert(isequal(block.sample_ids(:).', names));   % query order, not sorted
expected = ridge(X, y, 0.75, unseen);
close(block.values, expected, 1e-10);
assert(isequaln(nirs4all.fromNativeJSON(nativeJson), outcome));
unnamed = model.predict(unseen);
assert(isequal(unnamed.outputs(1).predictions(1).sample_ids(:).', {'predict:0', 'predict:1', 'predict:2', 'predict:3'}));
one = model.predict(unseen(4, :), 'sampleIds', 'b');
assert(isequal(one.outputs(1).predictions(1).values, block.values(4)));
% The values of a row add up to the distance between its prediction and the one of the background.
explained = model.explain(unseen, 'explain', struct('n_permutations', 2, 'group_width', 7));
assert(max(abs(explained.prediction(:) - unnamed.outputs(1).predictions(1).values(:))) < 1e-9);
moved = explained.prediction(:) - explained.expected_value(:);
assert(max(abs(sum(reshape(explained.attributions, size(unseen, 1), []), 2) - moved)) < 1e-9);
refuses(@() model.predict(unseen, 'sampleIds', 1:4), 'nirs4all:SampleIds');
refuses(@() model.predict(unseen(:, 1:6), 'sampleIds', names), 'nirs4all:NativeWorkflow');
end

function metadata_branch(X, recordText)
% The scaler of a site learns from the rows of the site; the rows of a query say their site.
sites = repmat({'north'; 'north'; 'south'; 'south'}, ceil(size(X, 1) / 4), 1);
column = ['"metadata":{"site":' jsonencode(sites(1:size(X, 1))) '},"sources"'];
recipe = ['{"schema":"dag-ml.pipeline-dsl.v1","dsl":[{"branch":{"by_metadata":"site","steps":' ...
    '[{"class":"n4m:preprocessing.scaling.standard_scale"}]}},{"merge":"features"},' ...
    '{"model":{"class":"n4m:models.regularized.ridge","params":{"alpha":0.75}}}]}'];
model = nirs4all.runPipeline(strrep(recordText, '"sources"', column), recipe);
site = @(names) struct('site', {names});
values = @(rows, names) model.predict(rows, 'metadata', site(names)).outputs(1).predictions(1).values(:);
both = values(X([1 1], :), {'north', 'south'});
assert(both(1) ~= both(2));
close(values(X(1, :), {'south'}), both(2), 1e-12);   % one row stays a list
refuses(@() model.predict(X(1, :)), 'nirs4all:NativeWorkflow');
refuses(@() values(X(1, :), {'east'}), 'nirs4all:NativeWorkflow');
end

function tuning(X, recordText, directory)
study = nirs4all.tune(recordText, 'trials', 2, 'archive', fullfile(directory, 'study.n4a'));
assert(isequaln(nirs4all.fromNativeJSON(study.native_json), study.outcome));
% Members that the decoded struct cannot represent.
assert(~isempty(regexp(study.native_json, '"refit_artifacts":\s*\[', 'once')));
assert(~isempty(regexp(study.native_json, ':\s*null', 'once')));
folder = nirs4all.exportTuning(study, fullfile(directory, 'study'));
loaded = nirs4all.loadTuning(folder);
assert(isequal(loaded.outcome.training_outcome.oof_averages, study.outcome.training_outcome.oof_averages));
[~, first] = nirs4all.predict(study, X, 'sampleIds', arrayfun(@(i) sprintf('q%d', i), 1:size(X, 1), 'UniformOutput', false));
[~, again] = nirs4all.predict(loaded, X, 'sampleIds', arrayfun(@(i) sprintf('q%d', i), 1:size(X, 1), 'UniformOutput', false));
assert(isequal(values(first), values(again)));
end

function workflow_and_conformal(recordText, directory)
workflow = nirs4all.run(recordText, 'preprocessing', 'raw', 'components', [1 2], ...
    'archive', fullfile(directory, 'workflow.n4a'));
assert(isequaln(nirs4all.fromNativeJSON(workflow.native_json), workflow.outcome));
loaded = nirs4all.load(nirs4all.export(workflow, [fullfile(directory, 'exported') '/']));
assert(isequal(loaded.config.components(:), workflow.config.components(:)));   % a column after a load
assert(isequal(rmfield(loaded.config, 'components'), rmfield(workflow.config, 'components')));

[calibration, X, truth] = calibration_fixture();
model = nirs4all.calibrate(workflow, calibration, 'coverages', [0.5 0.8], ...
    'archive', fullfile(directory, 'calibrated.n4a'));
query = arrayfun(@(i) sprintf('test.%02d', i), (1:numel(truth)).', 'UniformOutput', false);
prediction = nirs4all.predictCalibrated(model, X, query);
point = prediction.point_prediction.values(:);
% Split conformal radius: the ceil((n + 1) c)-th smallest absolute residual.
residuals = sort(abs(truth - point)); n = numel(residuals); coverages = [0.5 0.8];
for k = 1:2
    coverage = coverages(k); radius = residuals(ceil((n + 1) * coverage));
    cells = prediction.interval_block.intervals(k).cells;
    close([cells.lower].', point - radius, 1e-12);
    close([cells.upper].', point + radius, 1e-12);
end
[metrics, metricsJson] = nirs4all.conformalMetrics(model, prediction, truth, query);
assert(isequaln(metrics, nirs4all.conformalMetrics(model, prediction, truth.', query)));
assert(isequaln(metrics, nirs4all.fromNativeJSON(metricsJson)));
refuses(@() nirs4all.conformalMetrics(model, prediction, flipud(truth), flipud(query)), 'nirs4all:NativeWorkflow');

observed = struct('id', 'observed', 'kind', 'observed', 'severity', 0, 'seed', 0);
report = nirs4all.robustness(model, X, truth, query, 'scenarios', observed);
assert(isequal(report.scenarios(1).point_predictions(:), point));
end

function role_operation(X, y, ids)
request = struct('recipe', struct('pipeline', {{struct('class', 'n4m:models.regularized.ridge', ...
    'params', struct('alpha', 0.75))}}), 'sample_ids', {ids(:).'}, 'x', X, 'y', y(:));
[~, fitted] = nirs4all.roleOperation('fit', request);
all = nirs4all.roleOperation('apply', struct('fitted', fitted, 'x', X));
close(all.values, ridge(X, y, 0.75, X), 1e-10);
one = nirs4all.roleOperation('apply', struct('fitted', fitted, 'x', X(4, :)));
assert(isequal(one.values, all.values(4)));
end

function predictions = fitted(source, dataset)
result = nirs4all.runPortablePipeline(source, dataset);
predictions = result.variants{1}.predictions(:);
end

function result = values(replayText)
replay = nirs4all.fromNativeJSON(replayText);
result = replay.outputs(1).predictions(1).values;
end

function predicted = ridge(X, y, alpha, query)
% Ridge regression on autoscaled features (population deviation), from its
% normal equations.
center = mean(X, 1); scale = std(X, 1, 1); unit = @(M) bsxfun(@rdivide, bsxfun(@minus, M, center), scale);
Z = unit(X); slope = (Z.' * Z + alpha * eye(size(X, 2))) \ (Z.' * (y(:) - mean(y)));
predicted = unit(query) * slope + mean(y);
end

function fitted = pls1(X, y, components)
% Autoscaled PLS1 as least squares on an orthonormal Krylov basis.
Z = bsxfun(@rdivide, bsxfun(@minus, X, mean(X, 1)), std(X, 0, 1)); t = y(:) - mean(y);
basis = zeros(size(X, 2), 0); direction = Z.' * t;
for k = 1:components
    for pass = 1:2, direction = direction - basis * (basis.' * direction); end
    basis(:, k) = direction / norm(direction);
    direction = Z.' * (Z * basis(:, k));
end
scores = Z * basis;
fitted = mean(y) + scores * (scores \ t);
end

function close(actual, expected, tolerance)
assert(numel(actual) == numel(expected));
difference = max(abs(double(actual(:)) - double(expected(:))));
assert(difference <= tolerance, 'nirs4all:testFailed', 'Difference %g', difference);
end

function refuses(call, identifier)
try
    call();
catch err
    assert(strcmp(err.identifier, identifier), '%s', err.message);
    return
end
error('nirs4all:testFailed', 'Expected refusal %s', identifier);
end
