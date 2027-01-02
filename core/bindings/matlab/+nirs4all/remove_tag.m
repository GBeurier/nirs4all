function data = remove_tag(data, name)
%REMOVE_TAG Remove a tag from a dataset.
data = nirs4all.internal.datasetEdit(data, 'remove_tag', struct('name', name));
end
