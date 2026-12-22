function conformal_native()
% Calibrated archives after a move, one-row queries, structured queries and
% seeded robustness. The model and the cohorts come from
% fixtures/workflow_dense.json; the expected intervals are computed here.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(here);
directory = tempname(); mkdir(directory);
cleanup = onCleanup(@() rmdir(directory, 's')); %#ok<NASGU>
workflow = nirs4all.run(fileread(fullfile(here, 'fixtures', 'workflow_dense.json')), ...
    'archive', fullfile(directory, 'model.n4a'));
[calibration, X, truth] = calibration_fixture();
coverages = [0.8 0.9];
model = nirs4all.calibrate(workflow, nirs4all.dataset(calibration), 'coverages', coverages, ...
    'archive', fullfile(directory, 'calibrated.n4a'));

% Split conformal: the radius is the ceil((n + 1) c)-th smallest absolute
% calibration residual.
ids = arrayfun(@(i) sprintf('query.%02d', i), (1:size(X, 1)).', 'UniformOutput', false);
fitted = point(nirs4all.predict(workflow, X, 'sampleIds', ids));
residuals = sort(abs(truth - fitted)); n = numel(residuals);
queryX = X([3 8 1 11], :) * 1.05; query = {'new.z'; 'new.a'; 'new.m'; 'new.b'};
expected = point(nirs4all.predict(workflow, queryX, 'sampleIds', query));
prediction = nirs4all.predictCalibrated(model, queryX, query);
assert(isequal(prediction.sample_ids(:), query));   % query order, not sorted
for k = 1:numel(coverages)
    block = prediction.interval_block.intervals(k); radius = residuals(ceil((n + 1) * coverages(k)));
    assert(block.coverage == coverages(k) && all(strcmp({block.cells.status}, 'finite')));
    close([block.cells.lower].', expected - radius);
    close([block.cells.upper].', expected + radius);
end
queryY = expected + residuals(end) * [2; 0; -2; 0];   % two rows outside every interval
metrics = nirs4all.conformalMetrics(model, prediction, queryY, query);
assert(numel(metrics.coverages) == 2);

% The exported archive is complete: it replays after the first one is deleted.
relocated = nirs4all.exportCalibrated(model, fullfile(directory, 'relocated.n4a'));
delete(model.archive);
loaded = nirs4all.loadCalibrated(relocated);
replay = nirs4all.predictCalibrated(loaded, queryX, query);
assert(isequal(replay.interval_block.intervals, prediction.interval_block.intervals));
single = nirs4all.predictCalibrated(loaded, queryX(1, :), query(1));
assert(numel(single.sample_ids) == 1);
close(single.interval_block.intervals(1).cells.lower, prediction.interval_block.intervals(1).cells(1).lower);
singleMetrics = nirs4all.conformalMetrics(loaded, single, queryY(1), query(1));
assert(numel(singleMetrics.coverages) == 2);

% An IO dataset gives the same rows as a matrix with its sample IDs.
structured = nirs4all.dataset(query_record(calibration, queryX, query));
matched = nirs4all.predictCalibrated(loaded, structured);
assert(isequal(matched.sample_ids(:), query));
close(matched.point_prediction.values, expected);

report = nirs4all.robustness(loaded, queryX, queryY, query);
assert(strcmp(report.mode, 'clean_frozen'));
close(report.scenarios(1).point_predictions, expected);
noisy = report.scenarios(2).point_predictions(:);
assert(any(noisy ~= expected));
again = nirs4all.robustness(loaded, structured, queryY);
close(again.scenarios(1).point_predictions, expected);
assert(isequal(again.scenarios(2).point_predictions(:), noisy));   % same seed, same noise
other = nirs4all.robustness(loaded, queryX, queryY, query, 'scenarios', ...
    {struct('id', 'observed', 'kind', 'observed', 'severity', 0, 'seed', 0), ...
    struct('id', 'gaussian', 'kind', 'spectral_noise', 'severity', 0.01, 'seed', 2)});
assert(any(other.scenarios(2).point_predictions(:) ~= noisy));
one = nirs4all.robustness(loaded, queryX(1, :), queryY(1), query(1));
assert(numel(one.scenarios(1).point_predictions) == 1);
fprintf('conformal_native: intervals, archive move, one-row and dataset queries, seeded robustness.\n');
end

function record = query_record(text, X, ids)
% The calibration record with other rows, without targets, for prediction.
record = nirs4all.fromNativeJSON(text); rows = numel(ids);
record.origin_ids = ids; record.fold_ids = repmat({NaN}, rows, 1);
record.dataset.sample_ids = ids;
record.dataset.y = NaN; record.dataset.groups = NaN;
source = record.dataset.sources(1);
source.sample_ids = ids; source.feature_names = NaN;
source.axes = {'sample', 'wavelength'};
source.array = struct('dtype', 'float64', 'shape', {{rows, size(X, 2)}}, 'values', X);
record.dataset.sources = {source};
record.dataset.partitions = struct('dtype', '<U7', 'shape', {{rows}}, 'values', {repmat({'predict'}, rows, 1)});
record = nirs4all.nativeJSON(record, true);   % NaN writes null
end

function values = point(outcome)
values = outcome.outputs(1).predictions(1).values(:);
end

function close(actual, expected)
assert(isequal(size(actual(:)), size(expected(:))) && max(abs(actual(:) - expected(:))) < 1e-12);
end
