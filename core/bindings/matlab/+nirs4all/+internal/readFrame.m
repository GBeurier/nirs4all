function frame = readFrame(bytes)
%READFRAME The answer that Core writes as a frame: a JSON header, then the numbers of the columns.
%   FRAME has record, the exact JSON text of the record; text; tables, a struct array with name, notes, names and
%   columns; and files, a struct array with name and bytes. A missing number is NaN and a missing text is ''.
%   Column k of a table has the name names{k} and the values columns{k}.
bytes = bytes(:); start = 8 + double(typecast(bytes(5:8), 'uint32'));
header = native2unicode(bytes(9:start).', 'UTF-8');
[texts, names] = nirs4all.internal.parts(header); heads = cell2struct(texts(:), names(:), 1);
frame = struct('record', heads.record, 'text', jsondecode(heads.text));
frame.tables = struct('name', {}, 'notes', {}, 'names', {}, 'columns', {}); frame.files = struct('name', {}, 'bytes', {});
block = @(head) bytes(start + head.at + (1:head.size));
for head = nirs4all.internal.cells(nirs4all.internal.fromJSON(heads.tables))
    own = nirs4all.internal.cells(head{1}.columns);
    frame.tables(end + 1) = struct('name', head{1}.name, 'notes', {nirs4all.internal.cells(head{1}.notes)}, ...
        'names', {cellfun(@(one) one.name, own, 'UniformOutput', false)}, ...
        'columns', {cellfun(@(one) column(one, block(one)), own, 'UniformOutput', false)});
end
for head = nirs4all.internal.cells(nirs4all.internal.fromJSON(heads.files))
    frame.files(end + 1) = struct('name', head{1}.name, 'bytes', block(head{1}));
end
end

function values = column(head, bytes)
switch head.type
    case {'f64', 'int'}, values = typecast(bytes, 'double');
    case 'bool'
        values = bytes == 1; missing = bytes == 255;
        if any(missing), values = double(values); values(missing) = NaN; end
    otherwise
        codes = double(typecast(bytes, 'uint32')); own = [nirs4all.internal.cells(head.values) {''}];
        codes(codes == 4294967295) = numel(own) - 1; values = reshape(own(codes + 1), [], 1);
end
% The rows of a dataset count from one in this language.
if strcmp(head.name, 'positions'), values = values + 1; end
end
