function data = setTag(data, name, sampleIds, values)
%SETTAG Mark sample ids with one value or a value per row.
options.name = name; options.sample = nirs4all.internal.cells(sampleIds); options.values = values;
data = nirs4all.internal.datasetEdit(data, 'set_tag', options);
end
