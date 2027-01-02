function value = y(data, selector, include_augmented)
%Y Selected targets, with one column for each target. Use the pair 'y', 'raw' for labels. See nirs4all.rows.
if nargin < 2, selector = struct(); end
if nargin < 3, include_augmented = true; end
data = nirs4all.internal.asDataset(data); [fields, lists] = nirs4all.internal.selection(selector, include_augmented);
[names, columns] = data.ask('y', fields, lists); columns = nirs4all.internal.under(names, columns, 'target');
if any(cellfun(@iscell, columns))
    for k = 1:numel(columns), if ~iscell(columns{k}), columns{k} = num2cell(columns{k}(:)); end, end
end
value = horzcat(columns{:});
end
