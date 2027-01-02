function report = robustness(model, data, scenarios, varargin)
%ROBUSTNESS The errors of a model on DATA, as it is and after each change of its spectra.
%   MODEL is the result of nirs4all.run, one of its models, a session, the path of a .n4a file or a function handle.
%   Core selects the rows before calling the function. Rows without names have numbers
%   within this dataset. Scans of the same sample contribute one calibration score.
%   The function takes X and optionally info (sample_ids, numbered_rows, groups and metadata).
%   It gives a column per target or a struct with values (probabilities) and classes. SCENARIOS is a cell array of structs with
%   kind ('spectral_noise', 'spectral_offset', 'spectral_slope', 'spectral_scale', 'spectral_shift', or for the
%   predictions alone 'prediction_noise' or 'prediction_bias'), severity
%   and optional random_state, or with operator, an augmentation of nirs4all-methods.
%   Options: mode, 'clean_frozen' (by default: the model and the calibration stay), 'matched_recalibration' or
%   'structural_refit', which fits the recipe again on training; calibration, a result of nirs4all.calibrate or
%   a struct with data and the options of nirs4all.calibrate; slice_by, metadata columns whose parts have their own
%   errors; sources, the sources to change; selector (as in nirs4all.rows), training_ids, operands and random_state (default 0).
if nargin < 3, scenarios = {}; end
o = nirs4all.internal.options(struct('mode', 'clean_frozen', 'slice_by', {{}}, 'calibration', [], 'training', [], 'training_ids', [], ...
    'selector', '', 'sources', {{}}, 'operands', [], 'random_state', 0), varargin);
[audit, flags] = nirs4all.internal.auditMembers(o.calibration, o.slice_by, o.training_ids, struct());
training = ''; if ~isempty(o.training), [training, flags] = nirs4all.internal.sent(o.training, flags); end
report = nirs4all.internal.onDataset('robustness', model, data, o.selector, [{'mode', jsonencode(o.mode), 'random_state', nirs4all.internal.toJSON(o.random_state), 'scenarios', ...
    nirs4all.internal.scenarioList(scenarios), 'sources', nirs4all.internal.optional(o.sources, @nirs4all.internal.list), 'operands', nirs4all.internal.optional(o.operands), ...
    'training', training} audit], '', flags);
end
