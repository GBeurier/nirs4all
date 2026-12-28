function target_tables()
% The calibration and the partitions follow the same named columns in every language.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
c = jsondecode(fileread(fullfile(here, '..', '..', '..', 'conformance', 'functions', 'target_tables.json')));
cal = c.calibration;
fit = @(truth) nirs4all.calibrate_predictions(truth, c.targets, c.sample_ids, 'coverages', cal.coverage, 'training_ids', {'other'});
found = nirs4all.predict_calibrated(fit(cal.truth), cal.new, 'sample_ids', {'e', 'f'});
for band = found.intervals(:).', assert(isequal(band.upper, cal.upper(:, band.target))); end
scores = nirs4all.conformal_metrics(found, struct('ash', cal.new.ash, 'oil', cal.new.oil));
assert(all(cellfun(@(s) s.unit_coverage == 1, scores)));
bare = fit(c.position.values);
assert(isequal(nirs4all.internal.cells(bare.warnings), {c.position.warning}));
group = struct('site', {c.configuration.site});
data = nirs4all.dataset(struct('train_x', c.X, 'train_y', c.targets, 'train_group', group, ...
    'test_x', c.X, 'test_y', c.configuration.test_y, 'test_m', group));
assert(isequal(nirs4all.y(data, struct('partition', 'test')), c.position.values));
metadata = nirs4all.metadata(data);
assert(isequal(metadata.site(:), repmat(group.site(:), 2, 1)));
end
