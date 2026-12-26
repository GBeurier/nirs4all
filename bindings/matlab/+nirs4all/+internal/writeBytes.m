function writeBytes(path, bytes)
%WRITEBYTES Write a whole file or refuse.
file = fopen(path, 'wb'); if file < 0, error('nirs4all:Argument', 'Cannot write %s', path); end
count = fwrite(file, bytes, 'uint8');
if fclose(file) ~= 0 || count < numel(bytes), error('nirs4all:Argument', 'Cannot write %s', path); end
end
