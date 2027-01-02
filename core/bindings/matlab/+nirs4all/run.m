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
%     random_state    the seed. By default the one of the recipe, or one that Core sets: see result.random_state
%     refit          true, false for no final model, or struct('top_k', 3) for the three best variants. By default
%                    what the recipe says, or true
%     selection      the score that chooses the variant, as struct('metric', 'r2')
%     tuning         a search of the parameters of named steps, with space, metric, n_trials and its other
%                    options. storage, a folder, keeps the trials, and resume = true goes on with them.
%                    score_data has the rows that score the trials, and calibration_data those that
%                    calibrate their intervals: no model learns from them. progress_callback, a function,
%                    receives a struct with checkpoint, the finished trials, after each new one: it answers
%                    true, or false to stop the search
%     progress       a function that receives each finished task, with folds_done and folds_total. Its error
%                    stops the run. MATLAB has no progress
%     n_jobs          how many folds train at the same time, and -1 for one per processor
%     checkpoint     a file that keeps each finished fold: the same call goes on after a stop
%     save_artifacts  keep the scores, the predictions and the models in the workspace: true by default
%     workspace_path  the folder of the workspace: see nirs4all.get_active_workspace
%     save_charts     draw the chart steps in charts/ of the workspace: true by default
%     results_path    a folder that gets one folder with the results of each run
%     test_data       a dataset with test rows, when DATASET has none
%     source_id      the name of the one source to read: by default a recipe reads every source
%     keep_predictions   'scores' keeps the predictions of the refitted models alone, 'default' adds those of the folds,
%                    and 'all' those of the training rows of each fold
%     keep_models    'refits', or 'all' to keep the models of the folds too: see the option predictor of nirs4all.predict
%     prediction_names   names for the outputs of one fixed model that no target scores, as {'risk'} for a survival model
%
%   A metric, in selection, in refit, in tuning or in finetune_params of a step, is the name of one, or yours: a
%   function of the measured and the predicted values, or an object with a method score(measured, predicted). Then
%   direction says what is better, as struct('metric', @(y, p) max(abs(y - p)), 'direction', 'minimize').
%
%   RESULT has models, the best one, and the tables of the run: see help nirs4all.internal.Results. Its method predict predicts
%   with the best model, export writes this model, and save keeps the results.
%
%   Example:
%     X = randn(30, 20); y = X(:, 1) - X(:, 2);
%     recipe = {nirs4all.operator('n4m:preprocessing.scatter.snv'), ...
%         struct('model', nirs4all.operator('n4m:models.pls.pls_regression', 'n_components', 3))};
%     result = nirs4all.run(recipe, struct('X', X, 'y', y));
%     result.best.score('cv.rmse')
%     found = result.predict(X(1:3, :)); found.predicted
defaults = struct('name', '', 'session', [], 'random_state', [], 'refit', 'of the recipe', 'selection', [], 'tuning', [], 'n_jobs', [], ...
    'checkpoint', '', 'save_artifacts', true, 'workspace_path', '', 'save_charts', true, 'results_path', '', ...
    'test_data', [], 'source_id', '', 'prediction_names', [], 'progress', [], 'keep_predictions', 'default', 'keep_models', 'refits');
o = nirs4all.internal.options(defaults, varargin);
if ~isempty(o.session), o = nirs4all.internal.options(defaults, [o.session.options varargin]); end
follow = struct(); if ~isempty(o.progress), follow.task = o.progress; end
extra = struct('score_data', '', 'calibration_data', '');
if isfield(o.tuning, 'progress_callback')
    callback = o.tuning.progress_callback; follow.trials = @(found) callback(struct('checkpoint', found)); o.tuning = rmfield(o.tuning, 'progress_callback');
end
if ~isempty(o.tuning)
    o.tuning = nirs4all.internal.withMetric(o.tuning);
    for part = {'score_data', 'calibration_data'}
        if isfield(o.tuning, part{1}), extra.(part{1}) = nirs4all.internal.datasetText(o.tuning.(part{1})); o.tuning = rmfield(o.tuning, part{1}); end
    end
    if isfield(o.tuning, 'storage'), o.tuning.storage = nirs4all.internal.fullPath(o.tuning.storage); end
end
datasets = {dataset}; if iscell(dataset), datasets = dataset; end
refit = ''; if ~isequal(o.refit, 'of the recipe'), refit = nirs4all.internal.toJSON(nirs4all.internal.withMetric(o.refit)); end
names = '';
if iscell(o.prediction_names) || ~isempty(o.prediction_names), names = nirs4all.internal.list(o.prediction_names); end
beside = {'prediction_names', names, ...
    'name', jsonencode(char(o.name)), 'random_state', nirs4all.internal.optional(o.random_state), 'refit', refit, ...
    'selection', nirs4all.internal.optional(nirs4all.internal.withMetric(o.selection)), 'tuning', nirs4all.internal.optional(o.tuning)};
% What the user leaves as it is stays the choice of Core.
for name = {'keep_predictions', 'keep_models'}
    if ~strcmp(o.(name{1}), defaults.(name{1})), beside = [beside {name{1}, jsonencode(o.(name{1}))}]; end %#ok<AGROW>
end
workspace = '';
if o.save_artifacts, workspace = o.workspace_path; if isempty(workspace), workspace = nirs4all.get_active_workspace(); end, end
workspace = nirs4all.internal.fullPath(workspace);
items = cellfun(@nirs4all.internal.members, datasets(:).', 'UniformOutput', false);
items = cellfun(@(item) nirs4all.internal.object(item{:}), items, 'UniformOutput', false);
request = nirs4all.internal.object('datasets', ['[' strjoin(items, ',') ']'], 'pipeline', nirs4all.internal.recipeText(pipeline, true), beside{:}, ...
    'score_data', extra.score_data, 'calibration_data', extra.calibration_data, 'test_data', nirs4all.internal.optional(o.test_data, @nirs4all.internal.datasetText), ...
    'save_charts', nirs4all.internal.toJSON(logical(o.save_charts)), 'n_jobs', nirs4all.internal.optional(o.n_jobs), ...
    'checkpoint', nirs4all.internal.pathJSON(o.checkpoint), 'workspace', nirs4all.internal.pathJSON(workspace), 'results_path', nirs4all.internal.pathJSON(o.results_path));
flags = nirs4all.internal.flags('pipeline'); flags.source_id = o.source_id; kept = nirs4all.internal.Folder(); flags.destination = kept.at('results');
[answer, text] = nirs4all.internal.call('run', flags, request, '', follow);
if isfield(answer, 'results')
    pictures = {}; drawn = {}; charts = nirs4all.internal.member(text, 'charts'); if ~isempty(charts), drawn = nirs4all.internal.parts(charts); end
    for one = drawn
        pictures = [pictures nirs4all.internal.draw(jsondecode(nirs4all.internal.member(one{1}, 'run')), nirs4all.internal.member(one{1}, 'charts'), workspace)]; %#ok<AGROW>
    end
    result = nirs4all.internal.Results({answer.results}, {kept}, 'pictures', pictures);
else, result = nirs4all.internal.Results({}, {}, 'rows', answer); end
if ~isempty(o.session), o.session.model = result; end
end
