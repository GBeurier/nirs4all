setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
library = getenv('N4M_LIBRARY_PATH');
tune = @(data, archive) nirs4all.command('tuning-run', struct('archive', archive, 'methodsLibrary', library, 'runId', 'run:octave:tune', 'trials', 4, ...
    'seed', 91, 'metric', 'r2', 'sourceId', 'spectra', 'sampler', 'random'), fileread(data));
outcome = nirs4all.nativeJSON(tune('dataset.json', 'octave.n4a'));
[~, replay] = nirs4all.command('workflow-predict', struct('archive', 'octave.n4a', 'methodsLibrary', library, 'runId', 'run:octave:tune:predict'), fileread('predict.json'));
refused = '';
try, tune('heldout.json', 'octave-refused.n4a'); catch err, assert(~isempty(strfind(err.message, 'only train partition')), err.message); refused = 'only train partition'; end
assert(~isempty(refused) && ~exist('octave-refused.n4a', 'file'));
file = fopen('octave.json', 'w'); fprintf(file, '{"outcome":%s,"replay":%s,"refused":"%s"}', outcome, replay, refused); assert(fclose(file) == 0);
