1; % A script with a function.
function text = receipt(name, workspace, operation, fields)
% Write the exact text of one operation.
fields.read_only = true; pairs = [fieldnames(fields), struct2cell(fields)].';
[~, text] = nirs4all.workspace(workspace, operation, pairs{:});
file = fopen(name, 'w'); fprintf(file, '%s', text); fclose(file);
end
setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
[capabilities, raw] = nirs4all.command('workspace-capabilities');
assert(capabilities.operations.query.read_only && ~capabilities.operations.append.read_only);
file = fopen('octave-capabilities.json', 'w'); fprintf(file, '%s', raw); fclose(file);
view = jsondecode(receipt('list.json', 'moved', 'list', struct()));
assert(view.revision == 5 && numel(view.result.runs) == 2);
assert(numel(view.result.unavailable.missing) == 2);
try
    nirs4all.workspace('moved', 'list', 'expected_revision', view.revision - 1);
    error('Unexpected stale read');
catch failure
    assert(~isempty(strfind(failure.message, 'revision_conflict')), failure.message);
end
state = nirs4all.workspace('moved', 'export_state', 'artifact_id', 'custom', 'destination', 'extracted.bin', 'expected_revision', view.revision, 'read_only', true);
assert(strcmp(state.codec, 'future.v3'));
selected = nirs4all.workspace('moved', 'export_run', 'run_id', 'run:r', 'destination', 'selected.json', 'read_only', true);
assert(strcmp(selected.sha256, view.result.runs(2).sha256));
dataset = nirs4all.workspace('moved', 'export_dataset', 'datasetId', 'train.1', 'destination', 'train.json', 'read_only', true);
assert(strcmp(dataset.input_content_fingerprint, view.result.runs(1).input_content_fingerprint));
training = jsondecode(fileread('train.json'));
for host = {'python', 'r'}
    response = jsondecode(receipt([host{1} '-query.json'], 'moved', 'query', struct('run_id', ['run:' host{1}])));
    assert(strcmp(response.workspace_id, view.workspace_id));
    assert(strcmp(response.result.targets(1).target_name, training.dataset.target_names{1}));
    assert(strcmp(response.result.targets(2).target_name, training.dataset.target_names{2}));
end
try
    nirs4all.workspace('moved', 'predict', 'artifact_id', 'custom', 'predictionId', 'cold', 'dataset', struct());
    error('Unexpected controller admission');
catch failure
    assert(~isempty(strfind(failure.message, 'unavailable_controller')), failure.message);
end
disp('Octave read both runs and refused the unavailable controller');
