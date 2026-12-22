function workspace_score_summaries()
% Score summaries of an experiment with linked score reports, against values
% computed here from its predictions, and the refusal for one without links.
% fixtures/masked_results is described in masked_predictions.m.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(here);
root = tempname();
mkdir(root);
cleanup = onCleanup(@() rmdir(root, 's')); %#ok<NASGU>
linked = fullfile(root, 'linked');
view = nirs4all.saveExperiment(fullfile(here, 'fixtures', 'masked_results'), linked);
unlinked = experiment_fixture(root);
project = fullfile(root, 'project');
created = nirs4all.nativeWorkspace(project, 'create', struct('project_id', 'linked-score-summary'));
nirs4all.nativeWorkspace(project, 'import_experiment', ...
    struct('artifact', linked, 'expected_revision', created.revision));
run = view.run_id;
workspace = nirs4all.openWorkspace(project);
summaries = workspace.scoreSummaries(run);
assert(numel(summaries) == 1 && strcmp(summaries.variant_id, 'variant:base'));
assert(strcmp(summaries.cv_basis, 'fold_mean') && summaries.cv_fold_count == 3);
folds = arrayfun(@(k) rmse(nirs4all.resultPredictions(view, 'variant:base', 'val', sprintf('%d', k))), 0:2);
assert(abs(summaries.cv_scores.val.rmse - mean(folds)) < 1e-12);
assert(abs(summaries.final_scores.test.rmse - ...
    rmse(nirs4all.resultPredictions(view, 'variant:base', 'test', 'final'))) < 1e-12);

destination = fullfile(root, 'restored');
restored = nirs4all.importWorkspace(workspace.export(fullfile(root, 'summary.n4w')), destination);
assert(isequaln(restored.scoreSummaries(run), summaries));
nirs4all.nativeWorkspace(destination, 'remove_run', struct('workspace_id', restored.workspaceId, ...
    'run_id', run, 'expected_revision', restored.revision));
assertRefusal(@() restored.scoreSummaries(run), 'revision_conflict');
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
assertRefusal(@() workspace.scoreSummaries(run), 'workspace_identity_mismatch');
foreign.close();

workspace.close();
assertRefusal(@() workspace.scoreSummaries(run), 'Workspace is closed');
fprintf('PASS Core workspace Octave linked scores: %d folds, val RMSE %.16g, final test RMSE %.17g\n', ...
    summaries.cv_fold_count, summaries.cv_scores.val.rmse, summaries.final_scores.test.rmse);
end

function value = rmse(row)
% Mean over the targets of the root mean squared error of their observed cells.
width = double(row.target_width);
residual = reshape(double(row.y_pred(:)) - double(row.y_true(:)), width, []);
observed = true(size(residual));
if isfield(row, 'y_true_mask') && ~isempty(row.y_true_mask), observed(:) = row.y_true_mask(:); end
value = mean(arrayfun(@(t) sqrt(mean(residual(t, observed(t, :)) .^ 2)), 1:width));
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
