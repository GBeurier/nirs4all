function [names, texts] = rowsJSON(X, options)
%ROWSJSON Members of a request that give new rows: X, sampleIds and metadata, or dataset.
if ~isempty(options.dataset)
    if ~isempty(X) || ~isempty(options.sampleIds) || ~isempty(options.metadata)
        error('nirs4all:Pipeline', 'dataset holds the rows, the sample names and the metadata');
    end
    names = {'dataset'}; texts = {nirs4all.datasetJSON(options.dataset)};
    return;
end
if isempty(options.sampleIds)
    options.sampleIds = arrayfun(@(i) sprintf('predict:%d', i), 0:size(X,1)-1, 'UniformOutput', false);
end
names = {'x', 'sample_ids'}; texts = {nirs4all.featuresJSON(X), nirs4all.sampleIdsJSON(options.sampleIds)};
if ~isempty(options.metadata)
    names{end+1} = 'metadata'; texts{end+1} = nirs4all.nativeObjectJSON(options.metadata);
end
end
