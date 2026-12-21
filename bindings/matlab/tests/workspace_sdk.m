function workspace_sdk()
fixture = getenv('NIRS4ALL_EXPERIMENT_FIXTURE');
assert(~isempty(fixture), 'Set NIRS4ALL_EXPERIMENT_FIXTURE to a native model experiment');
root = tempname();
mkdir(root);
cleanup = onCleanup(@() rmdir(root, 's')); %#ok<NASGU>
project = fullfile(root, 'project');
createProject(project, fixture);

workspace = nirs4all.openWorkspace(project);
runs = workspace.runs(); run = runs(1).run_id;
rows = workspace.predictions(run); assert(numel(rows) == 5);
expected = jsondecode(fileread(fullfile(fixture, 'result_view.json')));
assert(isequaln(rows, expected.predictions));

data = jsondecode(fileread(getenv('NIRS4ALL_WORKSPACE_PREDICT_DATA')));
oracle = jsondecode(fileread(getenv('NIRS4ALL_WORKSPACE_PREDICT_ORACLE')));
session = workspace.session(run);
predicted = session.predict(data.x, data.sample_ids);
assert(isequal(predicted.sample_ids, data.sample_ids));
assert(isequal(predicted.shape(:), [size(data.x,1); 1]));
assert(max(abs(predicted.y_pred(:) - oracle.y_pred(:))) < 1e-12);
assert(all(isfield(predicted, {'intervals', 'metadata', 'model_name'})));
single = session.predict(data.x(1,:), data.sample_ids(1));
assert(isequal(single.sample_ids, data.sample_ids(1)));
assert(isequal(single.shape(:), [1; 1]));
assert(abs(single.y_pred(1) - oracle.y_pred(1)) < 1e-12);

label = native2unicode(uint8([195, 169]), 'UTF-8');
archive = fullfile(root, [label ' snapshot.n4w']);
destination = fullfile(root, [label ' imported']);
assert(strcmp(workspace.export(archive), archive));
imported = nirs4all.importWorkspace(archive, destination);
assert(isequaln(imported.predictions(run), rows));
importedSession = imported.session(run);
replayed = importedSession.predict(data.x, data.sample_ids);
assert(isequal(replayed.y_pred, predicted.y_pred));
assertRefusal(@() nirs4all.importWorkspace(archive, destination));
assertRefusal(@() workspace.export(archive));

nirs4all.nativeWorkspace(destination, 'remove_run', struct('workspace_id', imported.workspaceId, ...
    'run_id', run, 'expected_revision', imported.revision));
assertRefusal(@() imported.runs(), 'revision_conflict');
assertRefusal(@() importedSession.predict(data.x, data.sample_ids), 'revision_conflict');
imported.close();

movefile(project, fullfile(root, 'original'));
createProject(project, fixture);
foreign = nirs4all.openWorkspace(project);
assert(foreign.revision == workspace.revision);
assert(~strcmp(foreign.workspaceId, workspace.workspaceId));
foreign.close();
blocked = fullfile(root, 'foreign.n4w');
assertRefusal(@() workspace.export(blocked), 'workspace_identity_mismatch');
assert(exist(blocked, 'file') ~= 2);

workspace.close(); assert(session.closed);
assertRefusal(@() workspace.predictions(run), 'Workspace is closed');
assertRefusal(@() session.predict(data.x, data.sample_ids), 'Workspace session is closed');
disp('PASS Core workspace Octave query, replay, pack, unpack, pinning and lifecycle');
end

function createProject(project, fixture)
created = nirs4all.nativeWorkspace(project, 'create', struct('project_id', 'workspace-octave'));
nirs4all.nativeWorkspace(project, 'import_experiment', ...
    struct('artifact', fixture, 'expected_revision', created.revision));
end

function assertRefusal(call, message)
if nargin < 2, message = ''; end
try
    call();
catch err
    assert(isempty(message) || ~isempty(strfind(err.message, message)), err.message);
    return;
end
error('Expected workspace refusal');
end
