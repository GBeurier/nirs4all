setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
args = argv(); recipe = 'recipe.json'; if ~isempty(args), recipe = args{1}; end
data = 'dataset.json'; if exist('record.json', 'file'), data = 'record.json'; end
[~, recipe] = nirs4all.command('recipe-read', struct('input', recipe));
request = @(rest) sprintf('{"schema_version":1,"definition":%s%s}', strtrim(recipe), rest);
plan = nirs4all.command('portable-pipeline-plan', struct(), request(''));
[~, text] = nirs4all.command('portable-pipeline-run', struct('methods_library', getenv('N4M_LIBRARY_PATH')), ...
    request(sprintf(',"profile":"%s","dataset":%s', plan.profile, fileread(data))));
file = fopen('octave.json', 'w'); fprintf(file, '%s', text); assert(fclose(file) == 0);
