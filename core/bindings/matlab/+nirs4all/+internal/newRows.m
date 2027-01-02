function [pairs, flags] = newRows(data, names, flags)
%NEWROWS New rows in a request: a matrix with the names of its rows, or a dataset. FLAGS are the options of the command.
if isnumeric(data), data = struct('X', data); end
if ~isempty(names) && isstruct(data) && isfield(data, 'X') && ~isfield(data, 'sample_ids'), data.sample_ids = names; names = {}; end
bare = isstruct(data) && isscalar(data) && isfield(data, 'X') && isnumeric(data.X) && all(ismember(fieldnames(data), {'X', 'sample_ids', 'metadata'}));
if bare
    X = nirs4all.internal.matrix(data.X, 'X'); lists = {};
    if isfield(data, 'metadata') && ~isempty(data.metadata), [own, values] = nirs4all.internal.named(data.metadata, 'metadata'); lists = nirs4all.internal.prefixed('metadata', own, values); end
    if isfield(data, 'sample_ids') && ~isempty(data.sample_ids), [~, ids] = nirs4all.internal.nameList(data.sample_ids, 'sample_ids', size(X, 1)); lists = [{'row.name', ids} lists]; end
    [columns, others] = nirs4all.internal.columnsOf(lists);
    % The frame of bare rows has no place for a column with cells of several kinds.
    bare = isempty(others);
end
if ~bare
    [text, flags] = nirs4all.internal.sent(data, flags); pairs = {'dataset', text};
    if ~isempty(names), pairs = [pairs {'sample_ids', nirs4all.internal.nameList(names, 'sample_ids')}]; end
    return
end
kept = nirs4all.internal.Folder(); nirs4all.internal.writeFrame(kept.at('data'), struct('columns', {columns}, 'arrays', {{'x', X}}));
flags.data = {kept}; pairs = {'x', '{"frame":0}'};
end
