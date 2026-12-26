function report = robustnessReport(data, reference, scenarios, varargin)
%ROBUSTNESSREPORT The errors of predictions that you made yourself, before and after each change of the spectra.
%   DATA has the targets. REFERENCE is a struct with points, a struct with sample_ids, values and optional
%   classes; each item of the cell array SCENARIOS also has its scenario. nirs4all.changeSpectra makes the changed
%   spectra. Options: mode, partition, sliceBy, calibration and trainingIds, as in nirs4all.robustness.
o = nirs4all.internal.options(struct('mode', 'clean_frozen', 'partition', '', 'sliceBy', {{}}, 'calibration', [], 'trainingIds', {{}}), varargin);
audit = nirs4all.internal.auditMembers(o.calibration, o.sliceBy, o.trainingIds); if isstruct(scenarios), scenarios = num2cell(scenarios(:).'); end
cases = cellfun(@caseText, scenarios(:).', 'UniformOutput', false);
report = nirs4all.internal.warn(nirs4all.internal.call('robustness-predictions', struct('methods_library', nirs4all.internal.library()), nirs4all.internal.object('dataset', nirs4all.internal.datasetText(data), ...
    'partition', nirs4all.internal.optional(o.partition, @jsonencode), 'mode', jsonencode(o.mode), 'reference', caseText(reference), ...
    'scenarios', ['[' strjoin(cases, ',') ']'], audit{:})));
end

function text = caseText(one)
pairs = {};
if isfield(one, 'scenario'), pairs = {'scenario', nirs4all.internal.toJSON(one.scenario)}; end
for name = {'points', 'calibration'}
    if ~isfield(one, name{1}) || isempty(one.(name{1})), continue; end
    part = one.(name{1}); values = part.values; if isrow(values) && numel(values) == numel(cellstr(part.sample_ids)), values = values(:); end
    classes = ''; if isfield(part, 'classes'), classes = nirs4all.internal.optional(part.classes, @nirs4all.internal.list); end
    pairs = [pairs {name{1}, nirs4all.internal.object('sample_ids', nirs4all.internal.list(nirs4all.internal.sampleNames(part.sample_ids, size(values, 1), 'sample_ids')), ...
        'values', nirs4all.internal.matrixJSON(values), 'classes', classes)}]; %#ok<AGROW>
end
text = nirs4all.internal.object(pairs{:});
end
