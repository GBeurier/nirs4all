function data = remove_tag(data, name)
%REMOVE_TAG Remove a tag from a dataset.
data = nirs4all.internal.asDataset(data); data = data.edit('remove_tag', {'name', jsonencode(name)}, {});
end
