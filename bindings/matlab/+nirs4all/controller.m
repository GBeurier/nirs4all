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
%                  []), the classes and the task. rand and randn start from the seed
%     predict      y = predict(state, x): one row for each row of x. A classifier gives its classes
%     predictProba p = predictProba(state, x): one column for each of info.classes, in their order
%     transform    x = transform(state, x). Without fit, transform(params, x)
%     task         'regression' (by default), 'classification', or both in a cell
%     multiOutput  true when y may have several columns
%     weights      true when fit reads info.weights
%     params       a struct with the default of each parameter. Core then refuses other names
%     columns      how many columns transform gives, for nirs4all.pipelineColumns: struct('form', 'exact') for as many
%                  as it receives, struct('form', 'exact', 'columns', 5), struct('form', 'at_most', 'columns', 5), or a
%                  function of params that returns one of them. 'exact' is a promise for every fit: a recipe that
%                  needs more columns is refused before the first one
made = nirs4all.internal.options(struct('fit', [], 'predict', [], 'predictProba', [], 'transform', [], 'task', 'regression', ...
    'multiOutput', false, 'weights', false, 'params', [], 'columns', []), varargin);
for name = {'fit', 'predict', 'predictProba', 'transform'}
    if ~isempty(made.(name{1})) && ~isa(made.(name{1}), 'function_handle')
        error('nirs4all:Argument', '%s must be a function handle', name{1});
    end
end
if isempty(made.transform) && (isempty(made.fit) || isempty(made.predict) && isempty(made.predictProba))
    error('nirs4all:Argument', 'A model needs fit, and predict or predictProba; a transformation needs transform');
end
made.task = cellstr(made.task);
if ~all(ismember(made.task, {'regression', 'classification'})), error('nirs4all:Argument', 'task is regression or classification'); end
made.kind = 'controller';
end
