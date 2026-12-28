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
if isequal(argv(), {'retirement'})
    request = jsondecode(fileread('retirement.json'));
    pin = struct('expected_workspace_id', request.workspace_id, 'expected_revision', request.revision);
    receipt('octave-retirement-list.json', 'restored', 'list', pin);
    receipt('octave-retirement-verify.json', 'restored', 'verify_objects', pin);
    for i = 1:numel(request.keys)
        fields = pin; fields.profile = request.keys(i).profile; fields.record_id = request.keys(i).record_id;
        receipt(sprintf('octave-retirement-%d.json', i - 1), 'restored', 'read_record', fields);
    end
    return;
end
catalog = jsondecode(receipt('octave-list.json', 'moved', 'list', struct()));
entry = catalog.result.runs(1);
assert(entry.model_retained && strcmp(entry.host_refit.requirement.runtime, 'python'));
fields = struct('run_id', entry.run_id, 'expected_revision', catalog.revision);
query = jsondecode(receipt('octave-query.json', 'moved', 'query', fields));
assert(strcmp(query.result.manifest.selected_variant_id, entry.winner_variant_id));
exported = nirs4all.workspace('moved', 'export_run', 'run_id', entry.run_id, 'expected_revision', catalog.revision, 'destination', 'export', 'read_only', true);
assert(strcmp(exported.sha256, entry.sha256));
