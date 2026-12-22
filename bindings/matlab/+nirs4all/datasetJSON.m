function text = datasetJSON(dataset)
%DATASETJSON Exact JSON text of a PublicDataset, JSON text or decoded struct.
%   Prefer the original text: a decoded struct no longer distinguishes null
%   from an empty array, so IO may refuse its optional members.
if isa(dataset, 'nirs4all.PublicDataset'), text = dataset.toJSON();
elseif ischar(dataset) || isstring(dataset), text = char(dataset);
else, text = nirs4all.nativeJSON(dataset, true); end
end
