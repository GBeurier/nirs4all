function answer = compare_preprocessings(raw, preprocessed, varargin)
%COMPARE_PREPROCESSINGS Compare the geometry of named datasets before and after preprocessing.
%   RAW has a matrix per dataset. PREPROCESSED has one such struct per preprocessing.
%   Keep samples in the same order. Options components and neighbors default to 10.
%   The summary ranks the mean fraction of the raw distance removed by metric,
%   'centroid_improvement' (default) or 'spread_improvement'. A zero distance has no ratio.
%   Give ANSWER to nirs4all.chart as explanation for preprocessing_planes, preprocessing_measures or dataset_distances.
request = nirs4all.internal.options(struct('components', 10, 'neighbors', 10, 'metric', 'centroid_improvement'), varargin);
request.raw = entries(raw);
request.preprocessed = entries(preprocessed);
flags = struct('methods_library', nirs4all.internal.library());
answer = nirs4all.internal.call('compare_preprocessings', flags, nirs4all.internal.toJSON(request));
end

function pairs = entries(sets)
names = fieldnames(sets);
pairs = cell(1, numel(names));
for i = 1:numel(names)
    value = sets.(names{i});
    if isstruct(value), value = entries(value); end
    pairs{i} = {names{i}, value};
end
end
