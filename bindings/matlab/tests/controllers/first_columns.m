function made = first_columns()
%FIRST_COLUMNS The first COUNT columns, whose number nirs4all.pipelineColumns knows.
made = nirs4all.controller('transform', @(params, x) x(:, 1:params.count), 'params', struct('count', 2), ...
    'columns', @(params) struct('form', 'exact', 'columns', params.count));
end
