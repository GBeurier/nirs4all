function public_multimodal_content(directory, coreCli)
% The content fingerprint of a dataset does not depend on how a host writes it.
% Without arguments the inputs come from multimodal_fixture. Pass a directory
% written by another SDK to compare with its content-expected.json.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(here);
if nargin < 2, coreCli = getenv('NIRS4ALL_CORE_CLI'); end
if nargin >= 1 && ~isempty(directory)
    expected = nirs4all.fromNativeJSON(fileread(fullfile(directory, 'content-expected.json')));
    for name = {'predict.json', 'logical-host-dataset.json', 'reordered-host-dataset.json'}
        assert(isequal(content(fileread(fullfile(directory, name{1})), coreCli), expected));
    end
    return;
end
directory = tempname(); mkdir(directory);
cleanup = onCleanup(@() rmdir(directory, 's')); %#ok<NASGU>
multimodal_fixture(directory);
text = fileread(fullfile(directory, 'predict.json'));
actual = content(text, coreCli);
assert(strcmp(actual.fingerprint, hash('sha256', actual.canonical_content_utf8)));
rewritten = fileread(fullfile(directory, 'predict-rewritten.json'));
assert(~strcmp(rewritten, text) && isequal(content(rewritten, coreCli), actual));
% One feature value, unit or sample ID that differs is another content.
record = nirs4all.fromNativeJSON(text); spectra = record.dataset.sources(1).array.values;
value = nirs4all.nativeJSON(spectra(2, 3)); changed = nirs4all.nativeJSON(spectra(2, 3) * (1 + eps));
assert(~isempty(strfind(actual.canonical_content_utf8, num2hex(spectra(2, 3))))); %#ok<STREMP>
for pair = {{value, changed}, {'"nm"', '"cm-1"'}, {'"new.a"', '"new.e"'}}
    other = strrep(text, pair{1}{:});
    assert(~strcmp(other, text) && ~strcmp(getfield(content(other, coreCli), 'fingerprint'), actual.fingerprint)); %#ok<GFLD>
end
fprintf('public_multimodal_content: equal content has one fingerprint, changed content another.\n');
end

function result = content(text, coreCli)
dataset = nirs4all.dataset(text, coreCli);
result = nirs4all.fromNativeJSON(dataset.invoke(dataset.toJSON(), 'dataset-content'));
end
