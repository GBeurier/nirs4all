function frame = predictionFrame(record, names, columns)
%PREDICTIONFRAME A frame with RECORD and one table of predictions, whose columns have one cell for each row.
counts = cellfun(@numel, columns); other = find(counts ~= counts(1:min(1, end)), 1);
if ~isempty(other), error('nirs4all:Argument', '%s has %d rows, and %s has %d', names{1}, counts(1), names{other}, counts(other)); end
pairs = [names; columns]; [made, others] = nirs4all.internal.columnsOf(pairs(:).');
if ~isempty(others), error('nirs4all:Argument', '%s needs numbers alone, texts alone, or true and false', others{1}); end
frame = struct('record', record, 'tables', {{'predictions', made}});
end
