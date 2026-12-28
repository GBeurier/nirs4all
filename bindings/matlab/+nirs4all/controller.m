function made = controller(varargin)
%CONTROLLER A model or a transformation of Octave for a recipe.
%   Write a function that returns a controller, and put it on the path of Octave. A recipe names it:
%   nirs4all.operator('mymodel', 'alpha', 0.5). Core gives the rows of each fit and of each prediction.
%
%     function made = mymodel()
%     made = nirs4all.controller('fit', @learn, 'predict', @(state, x) x * state, 'params', struct('alpha', 1));
%     end
%     function state = learn(x, y, params)
%     state = (x.' * x + params.alpha * eye(size(x, 2))) \ (x.' * y);
%     end
%
%   Options:
%     fit          state = fit(x, y, params, info): fewer arguments are fine. The state goes in the model
%                  file: numbers, text, cells and structs. info has the seed, the weights of the rows (or
%                  []), the classes, task, groups, metadata, sample_ids and axis. rand and randn start from the seed
%     predict      y = predict(state, x): one row for each row of x. A classifier gives its classes
%     predict_proba p = predict_proba(state, x): one column for each of info.classes, in their order
%     transform    x = transform(state, x). Without fit, transform(params, x)
%                  predict, predict_proba and transform can take info as a third argument for the rows of this call
%     split        folds = split(x, y, params, info): a cell of structs with train and validation rows from 1
%     keep         keep(state, x, y, info): a logical column for the rows that stay. Without fit, state is params
%     metadata_only true when keep reads only info.metadata, before the folds, without fit
%     task         'regression' (by default), 'classification', or both in a cell
%     multi_output  true when y may have several columns
%     weights      true when fit reads info.weights
%     params       a struct with the default of each parameter. Core then refuses other names
%     columns      how many columns transform gives, for nirs4all.pipeline_columns: struct('form', 'exact') for as many
%                  as it receives, struct('form', 'exact', 'columns', 5), struct('form', 'at_most', 'columns', 5), or a
%                  function of params that returns one of them. 'exact' is a promise for every fit: a recipe that
%                  needs more columns is refused before the first one
made = nirs4all.internal.options(struct('fit', [], 'predict', [], 'predict_proba', [], 'transform', [], 'task', 'regression', ...
    'split', [], 'keep', [], 'metadata_only', false, 'multi_output', false, 'weights', false, 'params', [], 'columns', []), varargin);
for name = {'fit', 'predict', 'predict_proba', 'transform', 'keep', 'split'}
    if ~isempty(made.(name{1})) && ~isa(made.(name{1}), 'function_handle')
        error('nirs4all:Argument', '%s must be a function handle', name{1});
    end
end
model = ~isempty(made.predict) || ~isempty(made.predict_proba);
if made.metadata_only && (isempty(made.keep) || ~isempty(made.fit)), error('nirs4all:Argument', 'metadata_only needs keep without fit'); end
if ~isempty(made.split) || ~isempty(made.keep)
    if ~isempty(made.split) && (~isempty(made.fit) || ~isempty(made.keep)) || model || ~isempty(made.transform)
        error('nirs4all:Argument', 'Give a splitter, a filter, a transformation or a model');
    end
elseif isempty(made.transform) && (isempty(made.fit) || ~model)
    error('nirs4all:Argument', 'A model needs fit, and predict or predict_proba; a transformation needs transform');
end
made.task = cellstr(made.task);
if ~all(ismember(made.task, {'regression', 'classification'})), error('nirs4all:Argument', 'task is regression or classification'); end
made.kind = 'controller';
end
