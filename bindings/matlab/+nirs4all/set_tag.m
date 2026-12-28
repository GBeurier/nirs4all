function data = set_tag(data, name, sample_ids, values)
%SET_TAG Mark sample ids with one value or a value per row.
options.name = name; options.sample = nirs4all.internal.cells(sample_ids); options.values = values;
data = nirs4all.internal.datasetEdit(data, 'set_tag', options);
end
