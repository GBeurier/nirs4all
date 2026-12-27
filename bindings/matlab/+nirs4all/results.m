function rows = results(object, what, varargin)
%RESULTS The scores and the predictions of a run.
%   OBJECT is the result of nirs4all.run, a session, an experiment of nirs4all.openExperiment, or a workspace.
%   WHAT is
%     'top'       the best rows by the validation score (by default). Its options are n, metric, partition, scope
%                 ('cv', 'folds' or 'refit'), ascending, groupBy, aggregated, aggregate, filters and arrays
%     'best'      final, the model that cross-validation chose, and cv, the best one in cross-validation
%     'query'     the rows that have each value of filters, as struct('partition', 'test')
%     'report'    one row for each model. With the option naming, 'ml', the scores have the names of machine learning
%     'models'    for each model name, its row in cross-validation and the one of its final model
%     'classes'   the classes of the final model, in the order of its probabilities
%     'notes'     the warnings, and in notices what Core set for you
%     'validate'  the scores that are no numbers
%     'compare'   the difference of two rows on the samples that both predict, for each pair of the filters in
%                 rows, as {struct('model_name', 'pls'), struct('model_name', 'ridge')}
%     'summary'   the mean and the spread of the scores in metrics, by the fields of a row in by
%     'steps'     the steps before the model: node, name, operator and params. nirs4all.transform reads them
%   ROWS is a cell array of structs. A row has its names, its scores, and sample_ids, y_true and y_pred.
if nargin < 2, what = 'top'; end
known = {'top', 'best', 'query', 'report', 'models', 'classes', 'notes', 'validate', 'compare', 'summary', 'steps'};
if ~any(strcmp(what, known)), error('nirs4all:Argument', 'results reads %s', strjoin(known, ', ')); end
request = nirs4all.internal.snake(varargin); request.name = what;
for name = {'group_by', 'by', 'metrics'}
    if isfield(request, name{1}) && ischar(request.(name{1})), request.(name{1}) = {request.(name{1})}; end
end
if any(strcmp(what, {'top', 'query'})) && ~isfield(request, 'arrays'), request.arrays = true; end
if isa(object, 'nirs4all.internal.Session'), object = object.model; end
if isa(object, 'nirs4all.internal.Model')
    source = {'model', object.native_json};
elseif isstruct(object) && isfield(object, 'kind') && strcmp(object.kind, 'workspace')
    source = {'results', stored(object)};
elseif isstruct(object) && isfield(object, 'kind') && strcmp(object.kind, 'experiment')
    source = {'results', ['[' object.native_json ']']};
else
    error('nirs4all:Argument', 'results reads the result of nirs4all.run, an experiment or a workspace');
end
answer = nirs4all.internal.call('results-read', struct(), nirs4all.internal.object(source{:}, 'request', nirs4all.internal.toJSON(request)));
rows = nirs4all.internal.cells(answer.rows);
switch what
    case 'best'
        rows = rows{1};
        for part = fieldnames(rows).', rows.(part{1}) = shaped(rows.(part{1})); end
    case 'validate', rows = rows{1};
    case 'steps'
    case 'classes'
        rows = rows{1}.classes; if ~isnumeric(rows), rows = nirs4all.internal.cells(rows); end
    case 'notes'
        rows = rows{1}; rows.warnings = nirs4all.internal.cells(rows.warnings); rows.notices = nirs4all.internal.cells(rows.notices);
    case 'models'
        for k = 1:numel(rows)
            for part = {'cv_entry', 'final_entry'}, rows{k}.(part{1}) = shaped(rows{k}.(part{1})); end
        end
    otherwise, rows = cellfun(@shaped, rows, 'UniformOutput', false);
end
end

% The results of every finished run of a workspace.
function text = stored(workspace)
view = nirs4all.workspace(workspace, 'list', 'readOnly', true); ids = {};
for run = nirs4all.internal.cells(view.runs), if strcmp(run{1}.profile, 'nirs4all.experiment.v2'), ids{end+1} = run{1}.run_id; end, end %#ok<AGROW>
text = '[]'; if isempty(ids), return; end
[~, text] = nirs4all.workspace(workspace, 'query', 'runId', ids, 'readOnly', true);
text = nirs4all.internal.member(text, 'result');
end

% The arrays of a row, by samples and targets or classes. A row without a target has NaN.
function row = shaped(row)
if ~isstruct(row) || ~isscalar(row), return; end
if isfield(row, 'best_params'), row.best_params = numbers(row.best_params); end
for name = {'y_true', 'y_pred', 'y_proba'}
    if ~isfield(row, name{1}) || isempty(row.(name{1})), continue; end
    values = row.(name{1});
    if strcmp(name{1}, 'y_true') && isfield(row, 'y_true_mask') && ~isempty(row.y_true_mask), values(~logical(row.y_true_mask)) = NaN; end
    field = [name{1} '_shape'];
    if isfield(row, field) && numel(row.(field)) == 2, values = reshape(values, row.(field)(2), row.(field)(1)).'; end
    row.(name{1}) = values;
end
end

function value = numbers(value)
if iscell(value)
    value = cellfun(@numbers, value, 'UniformOutput', false);
elseif isstruct(value) && isscalar(value)
    if isequal(fieldnames(value), {'float'}) && ischar(value.float)
        switch value.float
            case 'nan', value = NaN;
            case 'inf', value = Inf;
            case '-inf', value = -Inf;
        end
    else
        value = structfun(@numbers, value, 'UniformOutput', false);
    end
end
end
