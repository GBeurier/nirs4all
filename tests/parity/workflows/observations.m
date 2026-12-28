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
requests = jsondecode(fileread('requests.json'));
for i = 1:numel(requests)
    name = ['octave-' requests(i).key '.json'];
    try
        receipt(name, 'backup', 'query_observations', requests(i).fields);
    catch failure
        if isempty(strfind(failure.message, 'revision_conflict')), rethrow(failure); end
        file = fopen(name, 'w'); fprintf(file, '"revision_conflict"'); fclose(file);
    end
end
