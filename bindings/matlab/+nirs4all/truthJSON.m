function text = truthJSON(y, sampleIds)
%TRUTHJSON Encode observed targets as rows, one row per sample.
%   A row vector with one value per sample ID is a single target.
if isrow(y) && numel(y) > 1 && ~ischar(sampleIds) && numel(y) == numel(sampleIds), y = y(:); end
text = nirs4all.matrixJSON(y);
end
