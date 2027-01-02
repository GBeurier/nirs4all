function table = rows(data, selector, include_augmented)
%ROWS Positions from one, sample ids, partitions, origins and augmentations.
%   nirs4all.rows(data, struct('partition', 'train', 'site', 'A', 'score', '>=2'))
%   Give several values in a cell array. Pass false for include_augmented to omit copies.
if nargin < 2, selector = struct(); end
if nargin < 3, include_augmented = true; end
data = nirs4all.internal.asDataset(data); [fields, lists] = nirs4all.internal.selection(selector, include_augmented);
[names, columns] = data.ask('rows', fields, lists);
table = nirs4all.internal.asStruct(names, columns); table.position = table.position + 1;
end
