function answer = isFrame(path)
%ISFRAME Whether a file holds a frame, see readFrame.
file = fopen(path, 'rb'); answer = isequal(fread(file, [1 4], 'uint8=>char'), 'N4F1'); fclose(file);
end
