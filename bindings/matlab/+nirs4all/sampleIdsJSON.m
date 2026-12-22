function text = sampleIdsJSON(sampleIds)
%SAMPLEIDSJSON Encode IDs given as a cell array of text, a string array or char rows.
if ~(iscellstr(sampleIds) || ischar(sampleIds) || isstring(sampleIds))
    error('nirs4all:SampleIds', 'Sample IDs must be text: a cell array of character vectors, a string array or char rows');
end
text = jsonencode(reshape(cellstr(sampleIds), 1, []));
end
