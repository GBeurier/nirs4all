function trained_models()
% A file of a trained model predicts, and takes the place of a model in a recipe, without a new fit.
% An ONNX file needs ONNX Runtime: ORT_DYLIB_PATH names its library.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
place = tempname(); mkdir(place); cleanup = onCleanup(@() leave(place)); %#ok<NASGU>
previous = warning('off', 'all'); restore = onCleanup(@() warning(previous)); %#ok<NASGU>
functions = fullfile(here, '..', '..', '..', 'conformance', 'functions');
c = jsondecode(fileread(fullfile(functions, 'trained.json')));
data = struct('X', c.X, 'y', c.y); quiet = {'save_artifacts', false, 'save_charts', false};
split = struct('split', struct('class', 'kfold', 'params', struct('n_splits', 3)));

first = nirs4all.run({struct('model', nirs4all.operator('n4m:models.regularized.ridge', 'alpha', 0.1))}, struct('X', c.X, 'y', -c.y), quiet{:});
file = nirs4all.export(first, fullfile(place, 'first.n4a'));
own = nirs4all.predict(first, c.new); files = {file}; answers = {own.predicted(:)};
if ~isempty(getenv('ORT_DYLIB_PATH'))
    files{end + 1} = fullfile(functions, 'trained.onnx'); answers{end + 1} = c.expected(:);
end
for i = 1:numel(files)
    alone = nirs4all.predict(files{i}, c.new); assert(all(abs(alone.predicted(:) - answers{i}) < 1e-9));
    run = nirs4all.run({split, struct('model', files{i})}, data, quiet{:});
    used = nirs4all.predict(run, c.new); assert(all(abs(used.predicted(:) - answers{i}) < 1e-9));
    % The exported file holds the model.
    whole = nirs4all.export(run, fullfile(place, sprintf('whole%d.n4a', i)));
    again = nirs4all.predict(whole, c.new); assert(all(abs(again.predicted(:) - answers{i}) < 1e-9));
end
end

function leave(place)
rmdir(place, 's');
end
