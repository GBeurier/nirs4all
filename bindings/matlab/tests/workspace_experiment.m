% NIRS4ALL_EXPERIMENT_FIXTURE replaces the experiment written here.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(here);
root = tempname();
mkdir(root);
cleanup = onCleanup(@() rmdir(root, 's')); %#ok<NASGU>
fixture = getenv('NIRS4ALL_EXPERIMENT_FIXTURE');
if isempty(fixture), fixture = experiment_fixture(root); end
project = fullfile(root, 'project');
backup = fullfile(root, 'backup');
exact = fileread(fullfile(fixture, 'result_view.json'));
projection = nirs4all.fromNativeJSON(exact);
runId = projection.manifest.run_id;
created = nirs4all.nativeWorkspace(project, 'create', struct('project_id', 'experiment'));
fields = struct('artifact', fixture, 'expected_revision', created.revision);
if isfield(projection.manifest, 'host_refit')
    fields.workspace_id = created.workspace_id;
    nirs4all.nativeWorkspace(project, 'import_host_experiment', fields);
else
    nirs4all.nativeWorkspace(project, 'import_experiment', fields);
end
catalog = nirs4all.nativeWorkspace(project, 'list', struct(), 'readOnly', true);
nirs4all.nativeWorkspace(project, 'backup', ...
    struct('destination', backup, 'expected_revision', catalog.revision), 'readOnly', true);
rmdir(project, 's');
entry = catalog.result.runs(1);
assert(entry.model_retained, 'Use an experiment that retains fitted state');
if isfield(entry.members, 'host_state')
    model = entry.members.host_state;
else
    model = entry.members.model_n4a;
end
delete(fullfile(backup, 'objects', model.sha256));
[view, nativeJson] = nirs4all.openWorkspaceExperiment(backup, runId, ...
    'expectedRevision', catalog.revision);
assert(strcmp(view.workspace_id, catalog.workspace_id));
assert(view.workspace_revision == catalog.revision);
assert(strcmp(view.winner_variant_id, entry.winner_variant_id));
assert(strcmp(view.validation_level, 'core_workspace_projection'));
assert(isempty(view.model_archive));
assert(isequaln(view.view, projection));
assert(isequaln(nirs4all.resultPredictions(view), projection.predictions));
scores = nirs4all.resultCompare(view);
assert(numel(scores) == numel(projection.score_set.reports));
receipt = nirs4all.fromNativeJSON(nativeJson);
assert(isequaln(receipt.result, projection));
if ~isempty(strfind(exact, '9007199254740993'))
    assert(~isempty(strfind(nativeJson, '9007199254740993')));
end
sampleId = [native2unicode(uint8([195, 169]), 'UTF-8') 'chantillon:9007199254740993'];
if ~isempty(strfind(exact, sampleId))
    assert(~isempty(strfind(nativeJson, sampleId)));
    fprintf('Native receipt retains exact UTF-8 sample ID and wide position\n');
end
current = nirs4all.openWorkspaceExperiment(backup, runId);
assert(isequaln(current.view, view.view));
stale = false;
try
    nirs4all.openWorkspaceExperiment(backup, runId, 'expectedRevision', created.revision);
catch err
    stale = ~isempty(strfind(err.message, 'revision_conflict'));
end
assert(stale, 'A stale revision must be refused by Core');
assert(isequaln(nirs4all.nativeWorkspace(backup, 'list', struct(), 'readOnly', true), catalog));
fprintf('Native workspace experiment view: PASS (%d blocks, %d reports)\n', ...
    numel(view.predictions), numel(scores));
