function result = run(pipeline, dataset, varargin)
%RUN Train a recipe on a dataset.
%   Core makes the folds, trains each variant of the recipe, chooses the best one on the validation rows,
%   trains the final model on all the training rows, and scores it on the test rows.
%   PIPELINE is a cell array of steps (see nirs4all.operator), a struct with these steps in the field
%   pipeline, or the path or the text of a JSON or YAML recipe. DATASET is struct('X', X, 'y', y) with the
%   options of nirs4all.dataset, its result, or a file. A cell array of recipes or of datasets runs each
%   recipe on each dataset.
%
%   Options:
%     name           a name for the recipe in the results
%     randomState    the seed. By default the one of the recipe, or one that Core sets: see result.run
%     refit          true, false for no final model, or struct('top_k', 3) for the three best variants
%     selection      the score that chooses the variant, as struct('metric', 'r2')
%     tuning         a search of the parameters of named steps, with space, metric, n_trials and its other
%                    options. storage, a folder, keeps the trials, and resume = true goes on with them.
%                    score_data has the rows that score the trials, and calibration_data those that
%                    calibrate their intervals: no model learns from them. progress_callback, a function,
%                    receives a struct with checkpoint, the finished trials, after each new one: it answers
%                    true, or false to stop the search
%     progress       a function that receives each finished task, with folds_done and folds_total. Its error
%                    stops the run. MATLAB has no progress
%     nJobs          how many folds train at the same time, and -1 for one per processor
%     checkpoint     a file that keeps each finished fold: the same call goes on after a stop
%     saveArtifacts  keep the scores, the predictions and the models in the workspace: true by default
%     workspacePath  the folder of the workspace: see nirs4all.getActiveWorkspace
%     saveCharts     draw the chart steps in charts/ of the workspace: true by default
%     resultsPath    a folder that gets one folder with the results of each run
%     testData       a dataset with test rows, when DATASET has none
%     sourceId, predictionNames   for a recipe with steps and candidates: its source, and names for the
%                    outputs of a model without a score, as a survival model
%
%   nirs4all.results reads the scores, nirs4all.predict predicts with the model, and nirs4all.export writes it.
%
%   Example:
%     X = randn(30, 20); y = X(:, 1) - X(:, 2);
%     recipe = {nirs4all.operator('n4m:preprocessing.scatter.snv'), ...
%         struct('model', nirs4all.operator('n4m:models.pls.pls_regression', 'n_components', 3))};
%     result = nirs4all.run(recipe, struct('X', X, 'y', y));
%     found = nirs4all.predict(result, X(1:3, :)); found.y_pred
o = nirs4all.internal.options(struct('name', '', 'randomState', [], 'refit', true, 'selection', [], 'tuning', [], 'nJobs', [], ...
    'checkpoint', '', 'saveArtifacts', true, 'workspacePath', '', 'saveCharts', true, 'resultsPath', '', ...
    'testData', [], 'sourceId', '', 'predictionNames', {{}}, 'progress', []), varargin);
follow = struct(); if ~isempty(o.progress), follow.task = o.progress; end
search = ''; extra = struct('score_data', '', 'calibration_data', '');
if isfield(o.tuning, 'progress_callback')
    callback = o.tuning.progress_callback; follow.trials = @(found) callback(struct('checkpoint', found)); o.tuning = rmfield(o.tuning, 'progress_callback');
end
if ~isempty(o.tuning)
    kept = intersect(fieldnames(o.tuning), {'storage', 'study_name', 'resume'}); study = struct();
    for k = 1:numel(kept), study.(kept{k}) = o.tuning.(kept{k}); end
    for part = {'score_data', 'calibration_data'}
        if isfield(o.tuning, part{1}), extra.(part{1}) = nirs4all.internal.datasetText(o.tuning.(part{1})); o.tuning = rmfield(o.tuning, part{1}); end
    end
    if ~isempty(kept)
        if ~isfield(study, 'storage'), error('nirs4all:Argument', 'resume and study_name need storage, the folder of the trials'); end
        study.storage = nirs4all.internal.fullPath(study.storage); search = nirs4all.internal.toJSON(study); o.tuning = rmfield(o.tuning, kept);
    end
end
recipes = {pipeline}; if isempty(o.tuning) && areRecipes(pipeline), recipes = pipeline; end
datasets = {dataset}; if iscell(dataset), datasets = dataset; end
[texts, stack] = cellfun(@(one) nirs4all.internal.recipe(one, o), recipes(:).', 'UniformOutput', false);
workspace = '';
if o.saveArtifacts, workspace = o.workspacePath; if isempty(workspace), workspace = nirs4all.getActiveWorkspace(); end, end
workspace = nirs4all.internal.fullPath(workspace);
charts = 'false'; if o.saveCharts && o.saveArtifacts, charts = 'true'; end
items = cellfun(@(one) [nirs4all.internal.members(one) {'charts', charts, 'search_checkpoint', search, ...
    'score_data', extra.score_data, 'calibration_data', extra.calibration_data, 'test_data', nirs4all.internal.optional(o.testData, @nirs4all.internal.datasetText)}], ...
    datasets(:).', 'UniformOutput', false);
computing = {'n_jobs', nirs4all.internal.optional(o.nJobs), 'checkpoint', nirs4all.internal.pathJSON(o.checkpoint), 'workspace', nirs4all.internal.pathJSON(workspace), ...
    'results_path', nirs4all.internal.pathJSON(o.resultsPath)};
single = isscalar(texts) && isscalar(items);
if single
    item = items{1};
    % A record with steps is for DAG-ML alone: it knows no chart and no repetition.
    if ~stack{1} && ~isfield(jsondecode(texts{1}), 'schema') || stack{1}
        extra = ismember(item(1:2:end), {'charts', 'repetition'}); item([extra; extra]) = [];
    end
    place = 'pipeline'; if stack{1}, place = 'stack'; end
    request = nirs4all.internal.object(item{:}, place, texts{1}, 'prediction_names', nirs4all.internal.optional(o.predictionNames, @nirs4all.internal.list), computing{:});
else
    items = cellfun(@(item) nirs4all.internal.object(item{:}), items, 'UniformOutput', false);
    request = nirs4all.internal.object('datasets', ['[' strjoin(items, ',') ']'], 'pipelines', ['[' strjoin(texts, ',') ']'], computing{:});
end
flags = nirs4all.internal.ask('pipeline'); flags.source_id = o.sourceId;
[answer, text] = nirs4all.internal.call('pipeline-run', flags, request, '', follow);
answers = {text}; if ~single, answers = nirs4all.internal.parts(nirs4all.internal.member(text, 'runs')); end
kinds = {'runs', 'run'}; result = nirs4all.internal.Model(kinds{single + 1}, answer);
if o.saveCharts && o.saveArtifacts
    drawn = cellfun(@(one) nirs4all.internal.draw(one, workspace), answers, 'UniformOutput', false); result.charts = [drawn{:}];
end
end

% A list whose items are recipes, and not the steps of one.
function answer = areRecipes(value)
answer = iscell(value) && ~isempty(value) && all(cellfun(@(item) ~nirs4all.internal.isStep(item) && (ischar(item) || iscell(item) || ...
    isstruct(item) && (nirs4all.internal.isComplete(item) || any(isfield(item, {'pipeline', 'steps'})))), value(:)));
end
