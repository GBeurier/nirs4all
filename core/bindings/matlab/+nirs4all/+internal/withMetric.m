function value = withMetric(value)
%WITHMETRIC Options with the metric of the user in the field metric, as Core names it. A list has several options.
if iscell(value), value = cellfun(@nirs4all.internal.withMetric, value, 'UniformOutput', false);
elseif isstruct(value) && isscalar(value) && isfield(value, 'metric'), value.metric = nirs4all.internal.metric(value.metric);
elseif isstruct(value) && ~isscalar(value), value = arrayfun(@nirs4all.internal.withMetric, value(:).', 'UniformOutput', false);
end
end
