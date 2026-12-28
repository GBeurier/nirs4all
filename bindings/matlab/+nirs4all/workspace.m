function [result, text] = workspace(path, operation, varargin)
%WORKSPACE One operation of Core on a workspace.
%   PATH is the folder, or the result of nirs4all.open_workspace. nirs4all.command('workspace-capabilities') lists the
%   operations and their fields, as 'list', 'find_runs', 'query', 'read_records', 'save_recipe' or 'pack'.
%   The struct names one revision. After a write, reopen the folder or pass the path to use its latest revision.
%   The other arguments are pairs: the fields of the operation in snake_case, read_only, and expected_revision and
%   expected_workspace_id, which refuse a workspace that has changed. TEXT is the exact answer of Core, with its
%   revision.
fields = nirs4all.internal.pairs(varargin); read_only = 'false'; root = {}; pairs = {};
if isfield(fields, 'read_only'), if fields.read_only, read_only = 'true'; end, fields = rmfield(fields, 'read_only'); end
if isstruct(path)
    if ~isfield(fields, 'expected_workspace_id'), fields.expected_workspace_id = path.workspace_id; end
    root = {'opened_revision', jsonencode(path.revision)};
    path = path.path;
end
for name = fieldnames(fields).'
    value = fields.(name{1}); key = name{1};
    if any(strcmp(key, {'destination', 'source', 'artifact', 'archive'})), value = jsonencode(nirs4all.internal.fullPath(value));
    elseif strcmp(key, 'pipeline'), value = nirs4all.internal.recipeText(value);
    elseif strcmp(key, 'source_policies'), value = nirs4all.internal.scenarioList(value);
    else, value = nirs4all.internal.toJSON(value); end
    if any(strcmp(key, {'expected_revision', 'expected_workspace_id', 'at_revision'})), root = [root {key, value}]; %#ok<AGROW>
    else, pairs = [pairs {key, value}]; end %#ok<AGROW>
end
request = nirs4all.internal.object('schema', '"nirs4all.native-workspace.v1"', 'read_only', read_only, ...
    'operation', nirs4all.internal.object('name', jsonencode(operation), pairs{:}), root{:});
% Only the operations that predict need the library of Methods.
[answer, text] = nirs4all.internal.call('workspace', struct('workspace', nirs4all.internal.fullPath(path), 'methods_library', nirs4all.internal.library(false)), request);
result = answer.result;
end
