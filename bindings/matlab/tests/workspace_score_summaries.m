function workspace_score_summaries()
% Qualify linked score summaries against a Core project and its packed snapshot.
fixture = getenv('NIRS4ALL_LINKED_SUMMARY_FIXTURE');
unlinked = getenv('NIRS4ALL_EXPERIMENT_FIXTURE');
assert(~isempty(fixture), 'Set NIRS4ALL_LINKED_SUMMARY_FIXTURE to the linked score summary fixture directory');
assert(~isempty(unlinked), 'Set NIRS4ALL_EXPERIMENT_FIXTURE to an unlinked native experiment');
oracle = nirs4all.fromNativeJSON(fileread(fullfile(fixture, 'summary.json')));
root = tempname();
mkdir(root);
cleanup = onCleanup(@() rmdir(root, 's')); %#ok<NASGU>
project = fullfile(root, 'project');
copyfile(fullfile(fixture, 'core'), project);
workspace = nirs4all.openWorkspace(project);
summaries = workspace.scoreSummaries(oracle.run_id);
assert(isequaln(summaries, oracle.summary));
assert(numel(summaries) == 1);
assert(strcmp(summaries.cv_basis, 'fold_mean') && summaries.cv_fold_count == 3);
assert(abs(summaries.cv_scores.val.rmse - 1.347829153981485) < 1e-14);
assert(abs(summaries.final_scores.test.rmse - 1.0902385044310023) < 1e-14);

destination = fullfile(root, 'restored');
restored = nirs4all.importWorkspace(fullfile(fixture, 'summary.n4w'), destination);
assert(isequaln(restored.scoreSummaries(oracle.run_id), summaries));
nirs4all.nativeWorkspace(destination, 'remove_run', struct('workspace_id', restored.workspaceId, ...
    'run_id', oracle.run_id, 'expected_revision', restored.revision));
assertRefusal(@() restored.scoreSummaries(oracle.run_id), 'revision_conflict');
restored.close();

movefile(project, fullfile(root, 'original'));
created = nirs4all.nativeWorkspace(project, 'create', struct('project_id', 'unlinked-score-summary'));
nirs4all.nativeWorkspace(project, 'import_experiment', ...
    struct('artifact', unlinked, 'expected_revision', created.revision));
foreign = nirs4all.openWorkspace(project);
assert(foreign.revision == workspace.revision);
assert(~strcmp(foreign.workspaceId, workspace.workspaceId));
runs = foreign.runs();
assertRefusal(@() foreign.scoreSummaries(runs(1).run_id), 'score summaries require manifest.score_links');
assertRefusal(@() workspace.scoreSummaries(oracle.run_id), 'workspace_identity_mismatch');
foreign.close();

workspace.close();
assertRefusal(@() workspace.scoreSummaries(oracle.run_id), 'Workspace is closed');
fprintf('PASS Core workspace Octave linked scores: %d folds, val RMSE %.16g, final test RMSE %.17g\n', ...
    summaries.cv_fold_count, summaries.cv_scores.val.rmse, summaries.final_scores.test.rmse);
end

function assertRefusal(call, message)
try
    call();
catch err
    assert(~isempty(strfind(err.message, message)), err.message);
    return;
end
error('Expected score summary refusal');
end
