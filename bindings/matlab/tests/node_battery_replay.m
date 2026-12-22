function node_battery_replay(directory)
%NODE_BATTERY_REPLAY Predict the held-out rows from saved files only (see node_battery).
listed = dir(fullfile(directory, 'case*.mat'));
for i = 1:numel(listed)
    if ~isempty(strfind(listed(i).name, 'replayed')), continue; end
    prefix = fullfile(directory, listed(i).name(1:end-4)); query = load([prefix '.mat']);
    [package, packageError] = attempt(@() fromPackage(prefix, query)); %#ok<ASGLU>
    archive = []; archiveError = ''; %#ok<NASGU>
    if exist([prefix '.n4a'], 'file') == 2
        [archive, archiveError] = attempt(@() fromArchive(prefix, query)); %#ok<ASGLU>
    end
    save('-v7', [prefix '.replayed.mat'], 'package', 'packageError', 'archive', 'archiveError');
end
end

function [values, message] = attempt(action)
values = []; message = '';
try, values = action(); catch err, message = err.message; end
end

function values = fromPackage(prefix, query)
if ~isempty(query.fitted)
    reply = nirs4all.roleOperation('apply', struct('fitted', query.fitted, 'x', query.xTest));
    values = reply.values;
    return;
end
model = nirs4all.NativePipeline.load([prefix '.pipeline.json']);
reply = model.predict(query.xTest, 'sampleIds', query.idsTest); block = reply.outputs(1).predictions(1);
[found, at] = ismember(query.idsTest, block.sample_ids); assert(all(found));
values = block.values(at, :);
end

function values = fromArchive(prefix, query)
model = nirs4all.n4aInspect([prefix '.n4a']); model.sourceId = 'spectra';
reply = nirs4all.n4aPredict(model, 'record', [prefix '.test.json'], 'partition', 'predict');
[found, at] = ismember(query.idsTest, reply.sampleIds); assert(all(found));
values = reply.values(at, :);
end
