function payload = uncertaintyInput(X, sampleIds, sourceId, extras, cli)
%UNCERTAINTYINPUT Preserve owner IO JSON or explicit positional row arrays.
% Positional input carries no declaration of axes, units or physical groups.
structured = isa(X, 'nirs4all.PublicDataset') || isstruct(X) || ischar(X);
if structured
    if ~isempty(sampleIds), error('nirs4all:Uncertainty','Structured uncertainty uses Dataset sample IDs; omit sampleIds'); end
    if ~isa(X,'nirs4all.PublicDataset'), X = nirs4all.dataset(X, cli); end
    fields = {['"dataset":' X.toJSON()]};
    if ~isempty(sourceId), fields{end+1} = ['"source_id":' jsonencode(sourceId)]; end
else
    if isempty(sampleIds), error('nirs4all:Uncertainty','Positional uncertainty requires sampleIds'); end
    if ~isempty(sourceId), error('nirs4all:Uncertainty','sourceId requires a structured Dataset'); end
    fields = {['"x":' nirs4all.featuresJSON(X)], ['"sample_ids":' nirs4all.sampleIdsJSON(sampleIds)]};
end
names = fieldnames(extras);
for k=1:numel(names)
    fields{end+1} = [jsonencode(names{k}) ':' nirs4all.nativeJSON(extras.(names{k}))]; %#ok<AGROW>
end
payload = ['{' strjoin(fields, ',') '}'];
end
