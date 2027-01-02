function tables = transform(model, data, step, varargin)
%TRANSFORM New rows after the fitted steps of a model, as its prediction makes them.
%   MODEL and DATA are as in nirs4all.predict, with the option sample_ids for a matrix. STEP is the name of a
%   step, as 'snv', which the property steps of a model gives, or the node of a table. Without it, the rows are
%   those that the model reads. TABLES is a cell array: one table for a plain recipe, and one for each model of a stack or
%   branch that has the step. A table has sample_ids, values, node, name, branch, and in sources the names and
%   the wavelengths of its columns.
if nargin < 3, step = ''; end
o = nirs4all.internal.options(struct('sample_ids', {{}}), varargin);
[flags, kept] = nirs4all.internal.modelFlags(model, 'transform'); [rows, flags] = nirs4all.internal.newRows(data, o.sample_ids, flags); %#ok<ASGLU>
answer = nirs4all.internal.warn(nirs4all.internal.call('transform', flags, nirs4all.internal.object(rows{:}, 'step', nirs4all.internal.optional(step, @jsonencode))));
tables = nirs4all.internal.cells(answer.tables);
for k = 1:numel(tables)
    tables{k}.sample_ids = nirs4all.internal.cells(tables{k}.sample_ids).'; tables{k}.sources = nirs4all.internal.cells(tables{k}.sources);
    tables{k}.values = reshape(tables{k}.values, numel(tables{k}.sample_ids), []);
end
end
