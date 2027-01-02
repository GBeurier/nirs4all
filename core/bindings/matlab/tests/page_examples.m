function page_examples()
% Run the examples of the pages, page by page and in order. The package has README.md only; the checkout also docs/.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
docs = fullfile(here, '..', '..', '..', 'docs');
pages = {fullfile(here, '..', 'README.md'), fullfile(docs, 'installation.md'), fullfile(docs, 'getting_started.md'), ...
    fullfile(docs, 'datasets_and_folds.md'), fullfile(docs, 'native_workspace.md'), fullfile(docs, 'workspace-session-bridge.md')};
pages = pages(cellfun(@(page) exist(page, 'file') == 2, pages)); count = 0;
for page = pages
    place = tempname(); mkdir(place); previous = cd(place); addpath(place); back = onCleanup(@() leave(previous, place));
    inputs(place); count = count + run_page(page{1}, fileparts(here)); clear back
end
fprintf('page_examples: %d examples of %d pages ran.\n', count, numel(pages));
end

function count = run_page(page_, package_)
% The examples of one page share their variables, as in the session of a user. One that defines a function is its file.
blocks_ = regexp(strrep(fileread(page_), sprintf('\r'), ''), '(?<=\n)```matlab\n(.*?)\n```', 'tokens'); count = numel(blocks_);
X = rand(3, 8); sample_ids = {'a', 'b', 'c'}; names = sample_ids; %#ok<NASGU>
for index_ = 1:count
    code_ = strrep(blocks_{index_}{1}, '/path/to/nirs4all', package_);
    name_ = regexp(code_, '^function \w+ = (\w+)', 'tokens', 'once');
    if ~isempty(name_), out_ = fopen([name_{1} '.m'], 'w'); fwrite(out_, code_); fclose(out_); rehash(); continue; end
    try, evalc(code_); catch err_, error('%s, example %d: %s\n%s', page_, index_, err_.message, code_); end
end
end

function inputs(place)
% The files that the pages take as known: spectra.csv, new.csv and wheat.csv, and the workspaces `fruit` and `project` with a run on `corn`.
rand('state', 2); names = arrayfun(@(i) sprintf('s%d', i), 1:30, 'UniformOutput', false); X = rand(30, 8); y = 3 * X(:, 2) - X(:, 5) + 10;
table = @(rows, values) strrep(strjoin(arrayfun(@(i) strjoin([names(i), arrayfun(@(v) sprintf('%.6f', v), values(i, :), 'UniformOutput', false)], ';'), ...
    rows, 'UniformOutput', false), sprintf('\n')), '.', ',');
head = ['sample_id;' strjoin(arrayfun(@(i) sprintf('%d', i), 1100:20:1240, 'UniformOutput', false), ';')];
write(fullfile(place, 'spectra.csv'), sprintf('%s;protein\n%s\n', head, table(1:25, [X y]))); write(fullfile(place, 'new.csv'), sprintf('%s\n%s\n', head, table(26:30, X)));
rows = arrayfun(@(i) sprintf('p%d,%s%.6f', mod(i, 6), sprintf('%.6f,', X(i, :)), y(i)), 1:30, 'UniformOutput', false);
write(fullfile(place, 'wheat.csv'), sprintf('plot,%sprotein\n%s\n', sprintf('%d,', 1100:20:1240), strjoin(rows, sprintf('\n'))));
for name = {'fruit', 'project'}
    nirs4all.create_workspace(name{1}, name{1});
    nirs4all.run({struct('model', nirs4all.operator('n4m:models.regularized.ridge'))}, nirs4all.dataset(X, y, 'name', 'corn'), 'workspace_path', name{1});
end
end

function write(path, text), out = fopen(path, 'w'); fwrite(out, text); fclose(out); end
function leave(previous, place), cd(previous); rmpath(place); rmdir(place, 's'); end
