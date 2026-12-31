base = fileparts(fileparts(fileparts(mfilename('fullpath'))));
binding = getenv('NIRS4ALL_MATLAB');
if isempty(binding), binding = fullfile(base, 'bindings', 'matlab'); end
addpath(binding);
rows = jsondecode(fileread('data.json'));
found = nirs4all.predict('pipeline.n4a', rows);
found.values = mat2cell(found.y_pred, ones(1, size(found.y_pred, 1)), size(found.y_pred, 2));
out = fopen('octave.json', 'w');
fprintf(out, '%s', jsonencode(found));
fclose(out);
