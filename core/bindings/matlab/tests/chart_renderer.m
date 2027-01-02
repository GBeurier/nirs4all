function chart_renderer()
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(fullfile(here, 'controllers'));
data = struct('X', reshape(sin(1:80), 20, 4), 'y', cos(1:20).');
chart = nirs4all.chart('spectra', 'dataset', data, 'renderer', @draw_spectra);
path = nirs4all.chart(chart, 'file', [tempname() '.svg']);
assert(strcmp(fileread(path), '<svg><text>20 spectra</text></svg>'));
steps = {struct('chart_2d', struct('renderer', @draw_spectra)), struct('model', nirs4all.operator('n4m:models.regularized.ridge'))};
run = nirs4all.run(steps, data, 'workspace_path', tempname());
assert(numel(run.pictures) == 1 && strcmp(fileread(run.pictures{1}), fileread(path)));
end
