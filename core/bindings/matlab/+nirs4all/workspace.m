function [result, text] = workspace(path, operation, varargin)
%WORKSPACE One operation of Core on a workspace.
%   PATH is the folder, or the Workspace of nirs4all.open_workspace, whose methods do what a laboratory needs.
%   nirs4all.command('workspace-capabilities') lists the operations and their fields, as 'list', 'find_runs' or 'pack'.
%   A Workspace reads and writes the revision that it opened, and follows its own writes. The field dataset takes a
%   dataset for 'register_dataset', 'verify_dataset' and 'predict_matrix'.
%   The other arguments are pairs: the fields of the operation in snake_case, read_only, and expected_revision and
%   expected_workspace_id, which refuse a workspace that has changed. TEXT is the exact answer of Core, with its
%   revision.
fields = nirs4all.internal.pairs(varargin); root = {}; pairs = {}; opened = []; flags = struct();
if isa(path, 'nirs4all.internal.Workspace')
    opened = path; path = opened.path; root = {'opened_revision', jsonencode(opened.revision)};
    if ~isfield(fields, 'expected_workspace_id'), fields.expected_workspace_id = opened.workspace_id; end
end
for name = fieldnames(fields).'
    value = fields.(name{1}); key = name{1};
    if strcmp(key, 'dataset') && (isstruct(value) || isa(value, 'nirs4all.internal.Dataset')), [value, flags] = nirs4all.internal.sent(value, flags);
    elseif any(strcmp(key, {'path', 'results', 'predictions', 'destination', 'source', 'artifact', 'archive'})), value = jsonencode(nirs4all.internal.fullPath(value));
    elseif strcmp(key, 'recipe') && strcmp(operation, 'save_recipe'), value = nirs4all.internal.recipeText(value);
    else, value = nirs4all.internal.toJSON(value); end
    if any(strcmp(key, {'read_only', 'expected_revision', 'expected_workspace_id', 'at_revision'})), root = [root {key, value}]; %#ok<AGROW>
    else, pairs = [pairs {key, value}]; end %#ok<AGROW>
end
[result, text] = nirs4all.internal.operate(path, operation, nirs4all.internal.object('name', jsonencode(operation), pairs{:}), root, flags);
if ~isempty(opened) && ~isfield(fields, 'at_revision'), opened.moved(nirs4all.internal.fromJSON(nirs4all.internal.member(text, 'revision'))); end
end
