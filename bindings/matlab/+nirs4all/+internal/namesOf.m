function names = namesOf(prediction, given)
%NAMESOF The names of the rows of a prediction. Names that the user gives again must be the same.
names = prediction.sample_ids;
if isempty(given)
    if isempty(names), error('nirs4all:Argument', 'Give sampleIds, the names of the new samples'); end
    return
end
given = jsondecode(nirs4all.internal.nameList(given, 'sampleIds'));
if ~isempty(names) && ~isequal(names(:), given(:)), error('nirs4all:Argument', 'sampleIds must match the names of the predictions, in their order'); end
names = given;
end
