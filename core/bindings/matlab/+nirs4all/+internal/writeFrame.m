function bytes = writeFrame(record, names, columns)
%WRITEFRAME A frame for Core, as readFrame reads it: the JSON text RECORD and one table.
%   A column is a vector of numbers or of logical values, or a cell array of texts. Without columns there is no table.
heads = cell(size(names)); blocks = cell(size(names)); at = 0;
for i = 1:numel(names)
    [kind, block, values] = encoded(columns{i}); rows = numel(columns{i});
    heads{i} = nirs4all.internal.object('name', jsonencode(names{i}), 'type', jsonencode(kind), 'at', sprintf('%d', at), ...
        'size', sprintf('%d', numel(block)), 'values', values);
    blocks{i} = [block zeros(1, mod(-numel(block), 8), 'uint8')]; at = at + numel(blocks{i});
end
table = '';
if ~isempty(names), table = nirs4all.internal.object('name', '"predictions"', 'rows', sprintf('%d', rows), 'columns', ['[' strjoin(heads, ',') ']']); end
header = unicode2native(nirs4all.internal.object('record', record, 'tables', ['[' table ']']), 'UTF-8');
header = [header(:).' repmat(uint8(' '), 1, mod(-numel(header), 8))];
bytes = [uint8('N4F1') typecast(uint32(numel(header)), 'uint8') header blocks{:}];
end

function [kind, block, values] = encoded(column)
values = '';
if iscell(column) && ~all(cellfun(@ischar, column(:)))
    column(cellfun(@isempty, column)) = {NaN}; column = cellfun(@double, column);
end
if iscell(column)
    [names, ~, codes] = unique(column(:)); codes = uint32(codes(:).' - 1);
    missing = find(cellfun(@isempty, names)); if ~isempty(missing), codes(codes == missing - 1) = intmax('uint32'); end
    kind = 'text'; block = typecast(codes, 'uint8'); values = nirs4all.internal.toJSON(names(:).');
elseif islogical(column), kind = 'bool'; block = uint8(column(:).');
else, kind = 'f64'; block = typecast(double(column(:).'), 'uint8');
end
end
