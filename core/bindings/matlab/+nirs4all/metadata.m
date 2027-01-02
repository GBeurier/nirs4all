function value = metadata(data, selector, include_augmented)
%METADATA Selected metadata columns. See nirs4all.rows.
if nargin < 2, selector = struct(); end
if nargin < 3, include_augmented = true; end
data = nirs4all.internal.asDataset(data); [fields, lists] = nirs4all.internal.selection(selector, include_augmented);
[names, columns] = data.ask('metadata', fields, lists); [columns, names] = nirs4all.internal.under(names, columns, 'metadata');
value = nirs4all.internal.asStruct(names, columns);
end
