function frame = readFrame(path, arrays, most)
%READFRAME The contents of a frame, the file PATH of Core: a JSON header that places each block, then the blocks.
%   FRAME has record, the exact JSON text of the record; text; tables, a struct array with name, notes, names and
%   columns; files, a struct array with name and bytes; and arrays, a cell array of matrices, which stay in the file
%   when ARRAYS is false. A missing number is NaN and a missing text is ''. Column k of a table has the name names{k}
%   and the values columns{k}.
if nargin < 2, arrays = true; end
if nargin < 3, most = 2^24; end
file = fopen(path, 'rb', 'ieee-le'); if file < 0, error('nirs4all:Argument', 'Cannot read %s', path); end
closing = onCleanup(@() fclose(file)); %#ok<NASGU>
fseek(file, 4, 'bof'); count = fread(file, 1, 'uint32'); header = native2unicode(fread(file, [1 count], '*uint8'), 'UTF-8');
heads = struct('record', '{}', 'text', '""', 'tables', '[]', 'arrays', '[]', 'files', '[]'); [texts, names] = nirs4all.internal.parts(header);
for i = 1:numel(names), heads.(names{i}) = texts{i}; end
listed = @(name) nirs4all.internal.cells(nirs4all.internal.fromJSON(heads.(name)));
read = @(head, type, n) block(file, 8 + count + head.at, type, n, most);
frame = struct('record', heads.record, 'text', jsondecode(heads.text), 'arrays', {{}});
frame.tables = struct('name', {}, 'notes', {}, 'names', {}, 'columns', {}); frame.files = struct('name', {}, 'bytes', {});
for head = listed('tables')
    own = nirs4all.internal.cells(head{1}.columns); notes = {}; if isfield(head{1}, 'notes'), notes = nirs4all.internal.cells(head{1}.notes); end
    frame.tables(end + 1) = struct('name', head{1}.name, 'notes', {notes}, 'names', {cellfun(@(one) one.name, own, 'UniformOutput', false)}, ...
        'columns', {cellfun(@(one) column(one, read, head{1}.rows), own, 'UniformOutput', false)});
end
for head = listed('files'), frame.files(end + 1) = struct('name', head{1}.name, 'bytes', read(head{1}, 'uint8', head{1}.size)); end
if ~arrays, return; end
for head = listed('arrays')
    shape = [head{1}.shape(:).' 1]; values = read(head{1}, 'double', prod(shape));
    if strcmp(head{1}.order, 'column'), values = reshape(values, shape);
    else, values = permute(reshape(values, [fliplr(shape(1:end - 1)) 1]), [numel(shape) - 1:-1:1 numel(shape)]); end
    frame.arrays{end + 1} = values;
end
end

function values = block(file, at, type, count, most)
fseek(file, at, 'bof'); values = zeros(count, 1, type);
for from = 1:most:count
    to = min(from + most - 1, count); part = fread(file, to - from + 1, ['*' type]);
    if numel(part) <= to - from, error('nirs4all:Core', 'The answer of Core is not complete'); end
    values(from:to) = part;
end
end

function values = column(head, read, rows)
switch head.type
    case {'f64', 'int'}, values = read(head, 'double', rows);
    case 'bool'
        bytes = read(head, 'uint8', rows); values = bytes == 1; missing = bytes == 255;
        if any(missing), values = double(values); values(missing) = NaN; end
    otherwise
        codes = double(read(head, 'uint32', rows)); own = [nirs4all.internal.cells(head.values) {''}];
        codes(codes == 4294967295) = numel(own) - 1; values = reshape(own(codes + 1), [], 1);
end
% The rows of a dataset count from one in this language.
if strcmp(head.name, 'positions'), values = values + 1; end
end
