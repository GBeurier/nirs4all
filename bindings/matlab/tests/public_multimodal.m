function public_multimodal(directory, coreCli)
% Fit, export, cold load and prediction of the four-source predictor.
% Without arguments the inputs come from multimodal_fixture, whose expected
% predictions are computed in Octave. Pass a directory written by another SDK to
% replay its predictor.json, and predictor-wasm.json when there is one.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(here);
if nargin < 2, coreCli = getenv('NIRS4ALL_CORE_CLI'); end
output = tempname(); mkdir(output);
cleanup = onCleanup(@() rmdir(output, 's')); %#ok<NASGU>
if nargin < 1 || isempty(directory)
    directory = output; multimodal_fixture(directory);
end
new = nirs4all.dataset(fullfile(directory, 'predict.json'), coreCli);
expected = nirs4all.fromNativeJSON(fileread(fullfile(directory, 'expected.json')));
recipe = jsondecode(fileread(fullfile(directory, 'recipe.json')));
fresh = nirs4all.MultimodalPredictor.fit(recipe, fullfile(directory, 'train.json'), coreCli);
check(fresh.predict(new), expected);
fresh.export(fullfile(output, 'predictor-octave.json'));
fresh.close(); fresh.close();
saved = {fullfile(output, 'predictor-octave.json'), fullfile(directory, 'predictor.json'), ...
    fullfile(directory, 'predictor-wasm.json')};
saved = saved([true, cellfun(@(path) exist(path, 'file') == 2, saved(2:3))]);
for k = 1:numel(saved)
    replay = nirs4all.MultimodalPredictor.load(saved{k}, coreCli);
    check(replay.predict(new), expected);
    % Keep the exact canonical JSON; decoding and reencoding null changes host arrays.
    wrong = regexprep(new.toJSON(), '"wavelength":(\s*)"nm"', '"wavelength":$1"cm-1"');
    assert(~strcmp(wrong, new.toJSON()));
    refuses(@() replay.predict(nirs4all.dataset(wrong, coreCli)));
    refuses(@() replay.predict(fullfile(directory, 'train.json')));   % rows with targets
    replay.close();
end
fprintf('public_multimodal: fit and %d saved predictor(s) agree with the expected values.\n', numel(saved));
end

function check(result, expected)
assert(isequal(result.sample_ids(:), expected.sample_ids(:)));
assert(isequal(result.target_names(:), expected.target_names(:)));
assert(max(abs(result.values(:) - expected.values(:))) < 1e-8);
end

function refuses(call)
failed = false;
try, call(); catch, failed = true; end
assert(failed);
end
