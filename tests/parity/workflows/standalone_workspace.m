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
fixture = jsondecode(fileread('fixture.json'));
nirs4all.create_workspace('octave-project', 'standalone');
% The exact text of the prediction keeps its signed zeros and its singleton dimensions.
request = @(read_only) ['{"schema":"nirs4all.native-workspace.v1","read_only":' read_only ',"operation":' fileread('append.json') '}'];
try
    nirs4all.command('workspace', struct('workspace', 'octave-project'), request('true')); error('Unexpected write');
catch failure
    assert(~isempty(strfind(failure.message, 'read_only')), failure.message);
end
before = jsondecode(receipt('octave-write.json', 'octave-project', 'list', struct())); assert(before.revision == 0);
nirs4all.command('workspace', struct('workspace', 'octave-project'), request('false'));
key = struct('prediction_id', fixture.prediction_id);
written = jsondecode(receipt('octave-write.json', 'octave-project', 'read_prediction', key));
assert(isequal(written.result.prediction.sample_labels, fixture.prediction.sample_labels));
receipt('octave-list.json', 'backup', 'list', struct());
receipt('octave-read_prediction.json', 'backup', 'read_prediction', key);
receipt('octave-verify_objects.json', 'backup', 'verify_objects', struct());
