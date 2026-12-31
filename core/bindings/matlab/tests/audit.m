function audit()
% An ordinary function sees the selected scans and their columns, also after a change.
X = [(0:9).' (1:10).']; ids = arrayfun(@(i) sprintf('row%d', i), 0:9, 'UniformOutput', false);
groups = repelem({'a','b','c','d','e'}, 2);
data = nirs4all.dataset(X, X, 'sample_ids', ids, 'groups', groups, 'metadata', struct('leaf', {groups}), ...
    'repetition', 'leaf', 'partition', struct('train', 1:2, 'test', 3:10));
how = {'selector', struct('partition', 'test', 'leaf', {groups(3:end)}), 'training_ids', {'row2'}};
made = nirs4all.calibrate(@selected, data, 'coverages', 0.6, how{:});
assert(strcmp(made.guarantee, 'invalidated') && numel(made.calibrators) == 2);
assert(numel(made.unit_ids) == 4);
report = nirs4all.robustness(@selected, data, {struct('kind', 'spectral_offset', 'severity', 1)}, how{:});
assert(report.reference.trained_samples == 1 && report.scenarios.metrics(2).metrics.rmse == 1);
data = nirs4all.dataset(X, repmat({'a','b'}, 1, 5));
made = nirs4all.calibrate(@probabilities, data, 'training_ids', {'s0'});
assert(strcmp(made.guarantee, 'active') && numel(made.options.classes) == 2);
report = nirs4all.robustness(@probabilities, data, {});
assert(report.reference.metrics.metrics.accuracy == 1);
held = nirs4all.dataset(X, X(:, 1) + 0.25, 'sample_ids', ids, 'partition', struct('train', 1:2, 'test', 3:10));
fresh = nirs4all.dataset(X, X(:, 1) + 0.25, 'sample_ids', strcat('new', ids));
report = nirs4all.robustness(@(x) x(:, 1), fresh, {struct('kind', 'spectral_offset', 'severity', 1)}, ...
    'mode', 'matched_recalibration', 'training_ids', {'row0'}, 'calibration', struct('data', held, 'selector', struct('partition', 'test'), 'coverages', 0.8));
assert(report.reference.conformal.results.row_metrics.mean_width == 0.5);
assert(report.scenarios.conformal.results.row_metrics.mean_width == 1.5);
assert(strcmp(report.scenarios.conformal.guarantee, 'active'));
end

function y = selected(x, info)
assert(size(x, 1) == 8 && strcmp(info.sample_ids{1}, 'row2'));
assert(isequal(info.groups, info.metadata.leaf) && strcmp(info.groups{1}, 'b'));
y = x;
end

function y = probabilities(x, info)
assert(info.numbered_rows);
y = struct('classes', {{'a','b'}}, 'values', repmat([0.8 0.2; 0.1 0.9], size(x, 1) / 2, 1));
end
