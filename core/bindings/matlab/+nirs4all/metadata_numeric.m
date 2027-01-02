function value = metadata_numeric(data, column, selector, method, include_augmented)
%METADATA_NUMERIC Read a column as label or onehot values and their classes.
%   VALUE has values, with one column for each class when METHOD is 'onehot', and how, with method and classes.
if nargin < 3, selector = struct(); end
if nargin < 4, method = 'label'; end
if nargin < 5, include_augmented = true; end
data = nirs4all.internal.asDataset(data); [fields, lists] = nirs4all.internal.selection(selector, include_augmented);
[names, columns] = data.ask('metadata_numeric', [fields {'column', jsonencode(column), 'method', jsonencode(method)}], lists);
value = struct('values', [], 'how', columns{strcmp(names, 'how')}); classes = strcmp(names, 'classes');
if any(classes), value.how.classes = columns{classes}; end
if any(strcmp(names, 'values')), value.values = columns{strcmp(names, 'values')};
else, indicators = nirs4all.internal.under(names, columns, 'values'); value.values = horzcat(indicators{:}); end
end
