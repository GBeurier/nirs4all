function workspace_sdk()
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(here);
root = tempname();
mkdir(root);
cleanup = onCleanup(@() rmdir(root, 's')); %#ok<NASGU>
[fixture, workflow, X, sampleIds] = experiment_fixture(root);
project = fullfile(root, 'project');
createProject(project, fixture);
recordId = ['caf' native2unicode(uint8([195, 169]), 'UTF-8') '.1'];
payload = ['{"number":987654321098765432109876543210, "label":"' recordId '"}'];
runRef = appendRecords(project, recordId, payload);

workspace = nirs4all.openWorkspace(project);
record = workspace.record('test.records.v1', recordId);
assert(strcmp(record.record_id, recordId) && strcmp(record.payload_json, payload));
assert(strcmp(record.fingerprint, 'fixture-fingerprint'));
assert(strcmp(record.references.kind, 'run') && strcmp(record.references.run_id, runRef.run_id));
assert(strcmp(record.references.sha256, runRef.sha256));
page = workspace.records('test.records.v1');
if ~iscell(page), page = num2cell(page); end
assert(isequal(cellfun(@(item) item.record_id, page(:), 'UniformOutput', false), ...
    {'third'; 'second'; recordId}));
assert(isequaln(page{3}, record));
second = workspace.records('test.records.v1', 1, 1);
if iscell(second), second = second{1}; end
assert(isequaln(second, page{2}));
assert(numel(workspace.records('test.records.v1', 1)) == 2);
assert(isempty(workspace.records('test.records.v1', 0, 0)));
assert(isempty(workspace.records('test.records.v1', 10)));
assert(isempty(workspace.records('test.absent.v1')));
assert(isempty(workspace.record('test.records.v1', 'missing')));
otherRecord = workspace.record('test.other.v1', recordId);
assert(strcmp(otherRecord.payload_json, '{}'));

runs = workspace.runs(); run = runs(1).run_id;
rows = workspace.predictions(run); assert(numel(rows) == 5);
expected = nirs4all.fromNativeJSON(fileread(fullfile(fixture, 'result_view.json')));
assert(isequaln(rows, expected.predictions));

data = struct('x', X, 'sample_ids', {sampleIds});
direct = nirs4all.predict(workflow, X, 'sampleIds', sampleIds);
oracle.y_pred = direct.outputs(1).predictions(1).values;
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
assert(isequaln(imported.record('test.records.v1', recordId), record));
importedSession = imported.session(run);
replayed = importedSession.predict(data.x, data.sample_ids);
assert(isequal(replayed.y_pred, predicted.y_pred));
assertRefusal(@() nirs4all.importWorkspace(archive, destination));
assertRefusal(@() workspace.export(archive));

nirs4all.nativeWorkspace(destination, 'remove_run', struct('workspace_id', imported.workspaceId, ...
    'run_id', run, 'expected_revision', imported.revision));
assertRefusal(@() imported.runs(), 'revision_conflict');
assertRefusal(@() importedSession.predict(data.x, data.sample_ids), 'revision_conflict');
assertRefusal(@() imported.record('test.records.v1', recordId), 'revision_conflict');
assertRefusal(@() imported.records('test.records.v1'), 'revision_conflict');
imported.close();

movefile(project, fullfile(root, 'original'));
createProject(project, fixture);
[~, newest] = appendRecords(project, recordId, payload);
foreign = nirs4all.openWorkspace(project);
assert(foreign.revision == workspace.revision);
assert(~strcmp(foreign.workspaceId, workspace.workspaceId));
foreign.close();
blocked = fullfile(root, 'foreign.n4w');
assertRefusal(@() workspace.export(blocked), 'workspace_identity_mismatch');
assertRefusal(@() workspace.record('test.records.v1', recordId), 'workspace_identity_mismatch');
assertRefusal(@() workspace.records('test.records.v1'), 'workspace_identity_mismatch');
assert(exist(blocked, 'file') ~= 2);

workspace.close(); assert(session.closed);
assertRefusal(@() workspace.predictions(run), 'Workspace is closed');
assertRefusal(@() workspace.record('test.records.v1', recordId), 'Workspace is closed');
assertRefusal(@() workspace.records('test.records.v1'), 'Workspace is closed');
assertRefusal(@() session.predict(data.x, data.sample_ids), 'Workspace session is closed');
object = fopen(fullfile(project, 'objects', newest.result.sha256), 'wb');
assert(object ~= -1);
fwrite(object, uint8('damaged'), 'uint8');
assert(fclose(object) == 0);
assertRefusal(@() nirs4all.openWorkspace(project), 'object_integrity');
disp('PASS Core workspace Octave records, query, replay, pack, unpack, pinning and lifecycle');
end

function [runRef, newest] = appendRecords(project, recordId, payload)
catalog = nirs4all.nativeWorkspace(project, 'list', struct(), 'readOnly', true);
runRef = catalog.result.runs(1);
reference = struct('kind', 'run', 'run_id', runRef.run_id, 'sha256', runRef.sha256);
appendRecord(project, 'test.records.v1', recordId, payload, reference);
appendRecord(project, 'test.records.v1', 'second', '{}');
appendRecord(project, 'test.other.v1', recordId, '{}');
newest = appendRecord(project, 'test.records.v1', 'third', '{}');
end

function receipt = appendRecord(project, profile, recordId, payload, reference)
fields = struct('profile', profile, 'record_id', recordId, ...
    'fingerprint', 'fixture-fingerprint', 'payload_json', payload);
if nargin >= 5, fields.references = {reference}; end
receipt = nirs4all.nativeWorkspace(project, 'append_record', fields);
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
