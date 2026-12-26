function result = pipelineResults(object, name, request)
%PIPELINERESULTS Read the scored rows of runPipeline or runPipelines.
%   NAME is 'top' (the best rows by the validation score, by default), 'best' (the selected
%   model), 'query' (the rows with the values of 'filters'), 'compare' (each pair of the rows
%   that the cell array 'rows' names by filters, on the samples that both predict), 'summary'
%   (the mean and the spread of 'metrics' by the row fields 'by'), 'report' (the table of the
%   models), 'models' (the best row of each model name), 'notes' (the warnings, the notices
%   and the failed recipes), 'validate' (the scores that are not numbers), 'classes' (the
%   classes of the final model in the order of its probabilities: a cell array of names, or numbers)
%   or 'steps' (its steps before the models, with their node, name, operator and params).
%   REQUEST is a struct with n, metric, partition, scope ('cv', 'folds' or 'refit'), group_by,
%   ascending, aggregate, arrays, filters or naming.
%   A row has its scores, params, best_params, rank_notice, and y_true, y_pred and y_proba by
%   samples and targets or classes. Rows are in a cell array.
if nargin < 2, name = 'top'; end
if nargin < 3, request = struct(); end
if ~(isa(object, 'nirs4all.NativePipeline') || (isstruct(object) && isfield(object, 'runIds')))
    error('nirs4all:Pipeline', 'The results are those of runPipeline or runPipelines');
end
request.name = name;
if isfield(request, 'group_by') && ischar(request.group_by), request.group_by = {request.group_by}; end
for field = {'by', 'metrics'}
    if isfield(request, field{1}) && ischar(request.(field{1})), request.(field{1}) = {request.(field{1})}; end
end
if any(strcmp(name, {'top', 'query'})) && ~isfield(request, 'arrays'), request.arrays = true; end
record = nirs4all.requestJSON('model', object.nativeJson, 'request', nirs4all.nativeJSON(request));
answer = nirs4all.workflowCli(object.coreCli, 'results-read', record, struct());
rows = nirs4all.asCells(answer.rows);
switch name
    case 'best'
        result = rows{1};
        for part = fieldnames(result).', result.(part{1}) = shaped(result.(part{1})); end
    case 'validate'
        result = rows{1};
    case 'steps'
        result = rows;
    case 'classes'
        result = rows{1}.classes;
        if ischar(result), result = {result}; end
        result = result(:).';
    case 'notes'
        result = rows{1};
        result.warnings = texts(result.warnings); result.notices = texts(result.notices);
    otherwise
        result = cellfun(@shaped, rows, 'UniformOutput', false);
        for k = 1:numel(result)
            for part = {'cv_entry', 'final_entry'}
                if isfield(result{k}, part{1}), result{k}.(part{1}) = shaped(result{k}.(part{1})); end
            end
        end
end
end

function value = texts(value)
if isempty(value), value = {}; else, value = cellstr(value); end
end

function row = shaped(row)
if ~isstruct(row) || ~isscalar(row), return; end
for name = {'y_true', 'y_pred', 'y_proba'}
    if ~isfield(row, name{1}) || isempty(row.(name{1})), continue; end
    values = row.(name{1});
    if strcmp(name{1}, 'y_true') && isfield(row, 'y_true_mask') && ~isempty(row.y_true_mask)
        values(~logical(row.y_true_mask)) = NaN;
    end
    field = [name{1} '_shape'];
    if isfield(row, field) && numel(row.(field)) == 2
        values = reshape(values, row.(field)(2), row.(field)(1)).';
    end
    row.(name{1}) = values;
end
end
