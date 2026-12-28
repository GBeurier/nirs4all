function data = readDataset(rows, matrices, beside, input, target, tables)
%READDATASET The training record and the declarations for later edits.
if nargin < 6, tables = ''; end
[place, cleanup] = nirs4all.internal.temporary(); %#ok<ASGLU>
values = ''; inputs = beside.operands;
if ~isempty(matrices)
    parts = cellfun(@nirs4all.internal.matrixJSON, matrices, 'UniformOutput', false);
    values = ['[' strjoin(parts, ',') ']'];
end
[answer, text] = nirs4all.internal.call('dataset', struct('record', place), nirs4all.internal.object('input', input, 'target', target, ...
    'rows', rows, 'tables', tables, 'matrices', values, 'operands', inputs, 'editable', 'true'));
nirs4all.internal.warn(answer);
for name = fieldnames(beside).', beside.(name{1}) = nirs4all.internal.member(text, name{1}); end
data = struct('kind', 'dataset', 'record', fileread(place), 'beside', beside, 'inputs', inputs);
if isfield(answer, 'view')
    data.view = answer.view;
    if ~isempty(answer.order), matrices = cellfun(@(X) X(answer.order + 1, :), matrices, 'UniformOutput', false); end
    data.matrices = matrices;
end
end
