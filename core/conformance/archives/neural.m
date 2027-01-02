base = fileparts(fileparts(fileparts(mfilename('fullpath'))));
binding = getenv('NIRS4ALL_MATLAB');
if isempty(binding), binding = fullfile(base, 'bindings', 'matlab'); end
addpath(binding);
rows = jsondecode(fileread('data.json'));
predictions = nirs4all.predict('pipeline.n4a', rows);
found = nirs4all.command('onnx-neural-inspect', struct(), struct('archive', fullfile(pwd, 'pipeline.n4a')));
values = predictions.predicted;
found.values = mat2cell(values, ones(1, size(values, 1)), size(values, 2));
found.sample_ids = predictions.sample_ids;
found.target_names = cellfun(@(target) target.name, predictions.targets, 'UniformOutput', false);
out = fopen('octave.json', 'w');
fprintf(out, '%s', jsonencode(found));
fclose(out);
