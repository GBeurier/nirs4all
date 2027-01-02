function bytes = readBytes(path)
%READBYTES A whole file, as a row of uint8.
file = fopen(path, 'rb'); if file < 0, error('nirs4all:Argument', 'Cannot read %s', path); end
bytes = fread(file, [1 Inf], '*uint8'); fclose(file);
end
