function workspace_retained_inputs(project, output)
    % The training dataset that a run record retains, read back byte for byte.
    % Without arguments the project is written here from fixtures/workflow_dense.json.
    % Pass a project published by another SDK to read that one instead.
    here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(here);
    if nargin < 1, project = getenv('NIRS4ALL_WORKSPACE_RETAINED_INPUTS_FIXTURE'); end
    if isempty(project)
        root = tempname(); mkdir(root);
        rootCleanup = onCleanup(@() rmdir(root, 's')); %#ok<NASGU>
        project = publish(root, fullfile(here, 'fixtures', 'workflow_dense.json'));
    end
    if nargin < 2
        output = tempname();
        mkdir(output);
        outputCleanup = onCleanup(@() rmdir(output, 's')); %#ok<NASGU>
    end
    profile = 'nirs4all.python.run.v1';
    original = nirs4all.openWorkspace(project);
    cleanup = onCleanup(@() original.close());
    first = check(original, fullfile(output, 'octave-direct.json'), profile);
    refs = first.references;
    for index = 1:numel(refs)
        entry = unwrap(refs, index);
        if strcmp(entry.kind, 'dataset'), break; end
    end
    blocked = fullfile(output, 'octave-stale.json');
    fields = struct('dataset_id', entry.dataset_id, 'destination', blocked, ...
        'expected_workspace_id', original.workspaceId, 'expected_revision', original.revision - 1);
    try
        nirs4all.nativeWorkspace(original.path, 'export_dataset', fields, 'readOnly', true);
        error('Expected the stale catalog pin to be refused');
    catch exception
        assert(~isempty(strfind(exception.message, 'revision_conflict'))); %#ok<STREMP>
    end
    assert(exist(blocked, 'file') ~= 2);
    archive = original.export(fullfile(output, 'octave.n4w'));
    restored = nirs4all.Workspace.importSnapshot(archive, fullfile(output, 'octave-restored'));
    cleanupRestored = onCleanup(@() restored.close());
    assert(isequaln(first, check(restored, fullfile(output, 'octave-restored.json'), profile)));
    fprintf('PASS Octave %s\n', version());
end

function project = publish(root, dataset)
    experiment = experiment_fixture(root);
    project = fullfile(root, 'project');
    created = nirs4all.nativeWorkspace(project, 'create', struct('project_id', 'retained-inputs'));
    nirs4all.nativeWorkspace(project, 'import_experiment', ...
        struct('artifact', experiment, 'expected_revision', created.revision));
    catalog = nirs4all.nativeWorkspace(project, 'list', struct(), 'readOnly', true);
    run = catalog.result.runs(1);
    references = {struct('kind', 'run', 'run_id', run.run_id, 'sha256', run.sha256), ...
        struct('kind', 'dataset', 'dataset_id', 'training', 'artifact', dataset, ...
        'sha256', hash('sha256', fileread(dataset)))};
    nirs4all.nativeWorkspace(project, 'append_record', struct('profile', 'nirs4all.python.run.v1', ...
        'record_id', run.run_id, 'fingerprint', 'fixture', 'payload_json', '{}', 'references', {references}));
end

function record = check(workspace, destination, profile)
    runs = workspace.runs();
    records = workspace.records(profile);
    assert(numel(runs) == 1 && numel(records) == 1);
    run = unwrap(runs, 1);
    row = unwrap(records, 1);
    record = workspace.record(profile, row.record_id);
    assert(isequaln(row, record) && numel(record.references) == 2);
    refs = record.references;
    first = unwrap(refs, 1);
    second = unwrap(refs, 2);
    if strcmp(first.kind, 'run')
        runRef = first;
        datasetRef = second;
    else
        runRef = second;
        datasetRef = first;
    end
    assert(strcmp(runRef.kind, 'run') && strcmp(runRef.run_id, run.run_id) && strcmp(runRef.sha256, run.sha256));
    assert(strcmp(datasetRef.kind, 'dataset') && isequal(sort(fieldnames(datasetRef)), {'dataset_id'; 'kind'; 'sha256'}));
    fields = struct('dataset_id', datasetRef.dataset_id, 'destination', destination, ...
        'expected_workspace_id', workspace.workspaceId, 'expected_revision', workspace.revision);
    receipt = nirs4all.nativeWorkspace(workspace.path, 'export_dataset', fields, 'readOnly', true);
    assert(strcmp(receipt.workspace_id, workspace.workspaceId) && receipt.revision == workspace.revision);
    assert(strcmp(hash('sha256', fileread(destination)), datasetRef.sha256));
end

function value = unwrap(array, index)
    if iscell(array), value = array{index}; else, value = array(index); end
end
