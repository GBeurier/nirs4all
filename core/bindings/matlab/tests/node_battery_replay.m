function node_battery_replay(directory)
%NODE_BATTERY_REPLAY Predict the held-out rows from saved files only (see node_battery).
listed = dir(fullfile(directory, 'case*.mat'));
for i = 1:numel(listed)
    if ~isempty(strfind(listed(i).name, 'replayed')), continue; end %#ok<STREMP>
    prefix = fullfile(directory, listed(i).name(1:end-4)); query = load([prefix '.mat']); found = struct();
    if ~isempty(query.fitted), found.record = attempt(@() applied(query));
    else
        found.record = attempt(@() predicted([prefix '.model.n4a'], query));
    end
    if exist([prefix '.n4a'], 'file') == 2, found.archive = attempt(@() fromArchive(prefix, query)); end
    save('-v7', [prefix '.replayed.mat'], '-struct', 'found');
end
end

function answer = attempt(action)
answer = struct('values', [], 'message', '');
try, answer.values = action(); catch err, answer.message = err.message; end
end

function values = applied(query)
request = nirs4all.internal.object('fitted', query.fitted, 'x', nirs4all.internal.matrixJSON(query.xTest));
reply = nirs4all.command('role-apply', struct('methods_library', getenv('N4M_LIBRARY_PATH')), request); values = reply.values;
end

function values = predicted(file, query)
reply = nirs4all.predict(nirs4all.load_model(file), query.xTest, 'sample_ids', query.idsTest); values = reply.predicted;
if iscell(values), values = str2double(values); end   % a model of classes gives their names, and the battery their numbers
end

function values = fromArchive(prefix, query)
reply = nirs4all.command('n4a-predict', struct('archive', [prefix '.n4a'], 'expected_archive_sha256', fileread([prefix '.sha256']), 'entrypoint', 'predict-external', ...
    'source_id', 'spectra', 'partition', 'predict', 'request_id', 'request:battery', 'run_id', 'run:replay', 'methods_library', getenv('N4M_LIBRARY_PATH'), ...
    'methods_library_sha256', getenv('N4M_EXPECTED_LIBRARY_SHA256')), fileread([prefix '.test.json']));
[found, at] = ismember(query.idsTest, reply.sample_ids); assert(all(found));
values = reply.values(at, :);
end
