function [values, names] = tableColumns(values)
%TABLECOLUMNS Keep the labels of a table or a struct of columns.
names = '';
if isa(values, 'table'), values = table2struct(values, 'ToScalar', true); end
if isstruct(values)
    names = nirs4all.internal.list(fieldnames(values));
    columns = struct2cell(values).';
    columns = cellfun(@(v) v(:), columns, 'UniformOutput', false);
    if any(cellfun(@iscell, columns))
        for i = 1:numel(columns)
            if ~iscell(columns{i}), columns{i} = num2cell(columns{i}); end
        end
    end
    values = horzcat(columns{:});
end
end
