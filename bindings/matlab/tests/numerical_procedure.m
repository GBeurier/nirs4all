% Public functions of README.md and native_workspace.md that no other test calls. The numbers are worked out by hand.
addpath(fileparts(fileparts(mfilename('fullpath'))));

% Linear SHAP of y = 2 x1 - 3 x2 + 1 with the reference (0.5, 1): each value is coefficient * (x - reference).
% The rows are stored in another order than the requested one.
model = struct('kind', 'affine', 'coefficients', [2 -3], 'intercept', {{1}}, 'reference', [0.5 1]);
request = struct('source', struct('sample_ids', {{'b', 'a', 'c'}}, 'x', [1 2 0 4 3 -1], 'cols', 2), ...
    'sample_ids', {{'a', 'c'}}, 'operation', struct('method_id', 'diagnostics.explain.linear_shap', 'model', model));
[result, text] = nirs4all.runNumericalProcedure(request);
assert(isequal(result.sample_ids(:).', {'a', 'c'}));
assert(max(abs(result.outputs.attributions(:).' - [-1 -9 5 6])) < 1e-12);
assert(max(abs(result.outputs.expected.data(:).' - [-1 -1])) < 1e-12);
assert(max(abs(result.outputs.predictions.data(:).' - [-11 10])) < 1e-12);
assert(isequal(jsondecode(text), result));

capabilities = nirs4all.nativeWorkspaceCapabilities();
assert(isstruct(capabilities) && ~isempty(fieldnames(capabilities)));

% Each node of a training request gets the installation with the declared lock, whatever the order of the lists.
training = fullfile(fileparts(mfilename('fullpath')), '..', '..', 'rust', 'nirs4all', 'tests', 'fixtures', ...
    'methods', 'examples', 'fixtures', 'training', 'training_request_refit.v1.json');
if exist(training, 'file') == 2
    root = tempname(); mkdir(root);
    executable = fullfile(root, 'inert'); fid = fopen(executable, 'w'); fputs(fid, 'must not execute'); fclose(fid);
    project = fullfile(root, 'project'); nirs4all.nativeWorkspace(project, 'create', struct('project_id', 'fixture'));
    nodes = {'transform:snv', 'model:base'}; installations = {}; requirements = {};
    for i = 1:2
        component = fullfile(root, sprintf('component-%d', i)); fid = fopen(component, 'w'); fputs(fid, nodes{i}); fclose(fid);
        installations{i} = struct('runtime', 'example', 'executable', executable, ...
            'components', {{struct('id', 'lib', 'path', component)}});
        inventory = nirs4all.nativeWorkspace(project, 'runtime_inventory', ...
            struct('installation', installations{i}), 'readOnly', true);
        requirements{i} = struct('node', nodes{i}, 'runtime', 'example', 'lock_sha256', inventory.result.lock_sha256);
    end
    request = struct('schema', 'nirs4all.runtime-bind-training.v1', 'requirements', {requirements}, ...
        'installations', {installations([2 1])});
    [~, text] = nirs4all.bindTrainingRuntimes(training, request);
    assert(~isempty(regexp(text, '"transform:snv"\s*:\s*1')) && ~isempty(regexp(text, '"model:base"\s*:\s*0')), text);
    request.schema = 'unknown'; refused = false;
    try, nirs4all.bindTrainingRuntimes(training, request); catch, refused = true; end
    assert(refused);
    rmdir(root, 's');
else
    disp('numerical_procedure: runtime binding not run, no training request in this folder');
end
disp('numerical_procedure: passed');
