setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
if isequal(argv(), {'retirement'})
    request = jsondecode(fileread('retirement.json'));
    pin = struct('expected_workspace_id', request.workspace_id, 'expected_revision', request.revision);
    for operation = {'list', 'verify_objects'}
        [~, raw] = nirs4all.nativeWorkspace('restored', operation{1}, pin, 'readOnly', true);
        label = 'list';
        if strcmp(operation{1}, 'verify_objects'), label = 'verify'; end
        file = fopen(['octave-retirement-' label '.json'], 'w'); fprintf(file, '%s', raw); fclose(file);
    end
    for i = 1:numel(request.keys)
        fields = pin;
        fields.profile = request.keys(i).profile;
        fields.record_id = request.keys(i).record_id;
        [~, raw] = nirs4all.nativeWorkspace('restored', 'read_record', fields, 'readOnly', true);
        file = fopen(sprintf('octave-retirement-%d.json', i - 1), 'w'); fprintf(file, '%s', raw); fclose(file);
    end
    return;
end
[catalog, raw] = nirs4all.nativeWorkspace('moved', 'list', struct(), 'readOnly', true);
entry = catalog.result.runs(1);
assert(entry.model_retained && strcmp(entry.host_refit.requirement.runtime, 'python'));
file = fopen('octave-list.json', 'w'); fprintf(file, '%s', raw); fclose(file);
fields = struct('run_id', entry.run_id, 'expected_revision', catalog.revision);
[query, raw] = nirs4all.nativeWorkspace('moved', 'query', fields, 'readOnly', true);
assert(strcmp(query.result.manifest.selected_variant_id, entry.winner_variant_id));
file = fopen('octave-query.json', 'w'); fprintf(file, '%s', raw); fclose(file);
fields.destination = 'export';
receipt = nirs4all.nativeWorkspace('moved', 'export_run', fields, 'readOnly', true);
assert(strcmp(receipt.result.sha256, entry.sha256));
