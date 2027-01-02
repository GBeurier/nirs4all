function data = set_tag(data, name, sample_ids, values)
%SET_TAG Mark sample ids with one value or a value per row.
[~, ids] = nirs4all.internal.nameList(sample_ids, 'sample_ids'); fields = {'name', jsonencode(name)}; lists = {'sample', ids};
if ischar(values) || isscalar(values) && ~iscell(values), fields = [fields {'values', nirs4all.internal.toJSON(values, true)}]; else, lists = [lists {'values', values}]; end
data = nirs4all.internal.asDataset(data); data = data.edit('set_tag', fields, lists);
end
