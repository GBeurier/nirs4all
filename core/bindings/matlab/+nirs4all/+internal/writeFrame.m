function writeFrame(path, frame, most)
%WRITEFRAME Write a frame for Core in the file PATH, as readFrame reads it.
%   FRAME has some of these fields: record, its JSON text; columns, pairs of a name and an answer of column.m; tables,
%   pairs of a name and the columns of one table; arrays, pairs of a name and a matrix; view, the bytes of the rows that
%   a user edits. Numbers go from memory to the file in parts of MOST cells.
if nargin < 3, most = 2^24; end
f = struct('record', '{}', 'columns', {{}}, 'tables', {{}}, 'arrays', {{}}, 'view', []);
for name = fieldnames(frame).', f.(name{1}) = frame.(name{1}); end
% The columns of one length are one table.
rows = cellfun(@(one) numel(one.cells), f.columns(2:2:end));
for n = reshape(unique(rows), 1, []), own = [2 * find(rows == n) - 1; 2 * find(rows == n)]; f.tables = [f.tables {'rows', f.columns(own(:).')}]; end
cells_ = cellfun(@(table) cellfun(@(one) one.cells, table(2:2:end), 'UniformOutput', false), f.tables(2:2:end), 'UniformOutput', false);
blocks = [cells_{:} f.arrays(2:2:end)]; if ~isempty(f.view), blocks{end + 1} = f.view; end
widths = struct('double', 8, 'uint32', 4, 'uint8', 1);
sizes = cellfun(@(block) numel(block) * widths.(class(block)), blocks); starts = cumsum([0 sizes + mod(-sizes, 8)]);
spot = @(k) {'at', sprintf('%.0f', starts(k)), 'size', sprintf('%.0f', sizes(k))};

k = 0; tables = {}; arrays = {}; files = '';
for i = 1:2:numel(f.tables)
    heads = {}; own = f.tables{i + 1}; n = 0;
    for j = 1:2:numel(own)
        k = k + 1; place = spot(k); values = ''; one = own{j + 1}; n = numel(one.cells);
        if strcmp(one.kind, 'text'), values = nirs4all.internal.toJSON(one.words); end
        heads{end + 1} = nirs4all.internal.object('name', jsonencode(own{j}), 'type', jsonencode(one.kind), place{:}, 'values', values); %#ok<AGROW>
    end
    tables{end + 1} = nirs4all.internal.object('name', jsonencode(f.tables{i}), 'rows', sprintf('%d', n), 'columns', ['[' strjoin(heads, ',') ']']); %#ok<AGROW>
end
for i = 1:2:numel(f.arrays)
    k = k + 1; place = spot(k); shape = ['[' strjoin(arrayfun(@(n) sprintf('%d', n), size(f.arrays{i + 1}), 'UniformOutput', false), ',') ']'];
    arrays{end + 1} = nirs4all.internal.object('name', jsonencode(f.arrays{i}), 'shape', shape, 'order', '"column"', place{:}); %#ok<AGROW>
end
if ~isempty(f.view), place = spot(k + 1); files = nirs4all.internal.object('name', '"view"', place{:}); end
join = @(texts) ['[' strjoin([{} texts], ',') ']'];
header = unicode2native(nirs4all.internal.object('record', f.record, 'tables', join(tables), 'arrays', join(arrays), 'files', ['[' files ']']), 'UTF-8');
header = [header(:).' repmat(uint8(' '), 1, mod(-numel(header), 8))];

file = fopen(path, 'wb', 'ieee-le'); if file < 0, error('nirs4all:Argument', 'Cannot write %s', path); end
done = fwrite(file, 'N4F1', 'uint8') == 4 && fwrite(file, numel(header), 'uint32') == 1 && fwrite(file, header, 'uint8') == numel(header);
for k = 1:numel(blocks)
    block = blocks{k}; count = numel(block); type = class(block);
    for from = 1:most:count, part = block(from:min(from + most - 1, count)); done = done && fwrite(file, part, type) == numel(part); end
    fwrite(file, zeros(1, mod(-sizes(k), 8)), 'uint8');
end
if fclose(file) ~= 0 || ~done, error('nirs4all:Argument', 'Cannot write %s', path); end
end
