% Prediction rows with and without a target mask in one experiment.
% fixtures/masked_results is a native results directory from a grouped 3-fold run
% of the Python SDK on 16 samples with two targets, y0 = (i - 12) / 4 and
% y1 = (2 i - 31) / 8 for sample i = 0..15. Only y0 of sample 2 is missing, so
% the rows that contain sample 2 have a mask and the other rows do not.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
root = tempname(); mkdir(root); cleanup = onCleanup(@() rmdir(root, 's'));
experiment = fullfile(root, 'experiment'); project = fullfile(root, 'project');
view = nirs4all.saveExperiment(fullfile(here, 'fixtures', 'masked_results'), experiment);
created = nirs4all.nativeWorkspace(project, 'create', struct('project_id', 'masked'));
nirs4all.nativeWorkspace(project, 'import_experiment', ...
    struct('artifact', experiment, 'expected_revision', created.revision));
stored = nirs4all.openWorkspaceExperiment(project, view.run_id);
assert(iscell(stored.view.predictions), 'the fixture must mix rows with different fields');
raw = stored; raw.predictions = stored.view.predictions;
views = {view, stored, raw};
workspace = nirs4all.openWorkspace(project);
assert(isequaln(workspace.predictions(view.run_id), stored.predictions));
workspace.close();
for k = 1:numel(views)
    rows = nirs4all.resultPredictions(views{k});
    assert(isstruct(rows) && numel(rows) == 17 && isequal(views{k}.variant_ids(:), {'variant:base'}));
    masked = 0;
    for j = 1:numel(rows)
        i = double(rows(j).sample_indices(:));
        expected = reshape([(i - 12) / 4, (2 * i - 31) / 8].', [], 1);   % row-major cells
        cell02 = 2 * find(i == 2) - 1;
        if isempty(cell02)
            assert(isempty(rows(j).y_true_mask));
        else
            assert(isequal(find(~rows(j).y_true_mask(:)), cell02) && rows(j).y_true(cell02) == 0);
            expected(cell02) = 0; masked = masked + 1;
        end
        assert(isequal(rows(j).y_true(:), expected) && numel(rows(j).y_pred) == numel(expected));
    end
    assert(masked == 8);
    fold = nirs4all.resultPredictions(views{k}, 'variant:base', 'val', '2');
    assert(numel(fold) == 1 && numel(fold.sample_ids) == 4 && any(fold.sample_indices == 2));
    assert(numel(nirs4all.resultCompare(views{k})) == numel(view.score_set.reports));
end
fprintf('masked_predictions: mixed rows are read from an experiment and from a workspace.\n');
