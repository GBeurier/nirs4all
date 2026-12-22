function [record, X, truth] = calibration_fixture()
% Public dense cohort with new identities cal.00, cal.01, ... and shifted targets.
record = fileread(fullfile(fileparts(mfilename('fullpath')), 'fixtures', 'workflow_dense.json'));
decoded = nirs4all.fromNativeJSON(record);
X = decoded.dataset.sources(1).array.values;
ids = decoded.dataset.sample_ids; rows = numel(ids);
truth = decoded.dataset.y.values(:) + 0.125 * mod((1:rows).', 5) - 0.25;
for i = 1:rows
    record = strrep(record, ['"' ids{i} '"'], sprintf('"cal.%02d"', i - 1));
end
start = strfind(record, '"y":{'); start = start(1);
first = start + strfind(record(start:end), '"values":[') + 8;
stop = first(1) + find(record(first(1):end) == ']', 1) - 1;
record = [record(1:first(1)-1) nirs4all.nativeJSON(truth) record(stop+1:end)];
end
