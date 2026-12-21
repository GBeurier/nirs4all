setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
input = jsondecode(fileread('predict.json'));
options = {'trials', 4, 'seed', 91, 'metric', 'r2'};
model = nirs4all.tune(fileread('dataset.json'), options{:}, 'archive', 'octave.n4a');
replay = nirs4all.predict(model, input.x, 'sampleIds', input.sample_ids);
% jsondecode represents JSON arrays of one object as scalar structs.
replay.outputs.predictions = {replay.outputs.predictions};
replay.outputs = {replay.outputs};
replay.lineage = {replay.lineage};
refused = '';
try
    nirs4all.tune(fileread('heldout.json'), options{:}, 'archive', 'octave-refused.n4a');
catch err
    assert(~isempty(strfind(err.message, 'only train partition')), err.message);
    refused = 'only train partition';
end
assert(~isempty(refused) && ~exist('octave-refused.n4a', 'file'));
file = fopen('octave.json', 'w');
fputs(file, jsonencode(struct('outcome', model.outcome, 'replay', replay, 'refused', refused)));
assert(fclose(file) == 0);
