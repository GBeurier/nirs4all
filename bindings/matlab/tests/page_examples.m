function page_examples()
% Run the MATLAB/Octave examples that a user can copy, page by page and in order.
% The installed package has README.md only; the checkout also has the pages of docs/.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(here);
docs = fullfile(here, '..', '..', '..', 'docs');
pages = {fullfile(here, '..', 'README.md'), fullfile(docs, 'installation.md'), ...
    fullfile(docs, 'native_workspace.md'), fullfile(docs, 'workspace-session-bridge.md')};
pages = pages(cellfun(@(page) exist(page, 'file') == 2, pages));
directory = tempname(); mkdir(directory); previous = cd(directory);
cleanup = onCleanup(@() leave(previous, directory)); %#ok<NASGU>
count = 0;
for page = pages
    [~, name] = fileparts(page{1}); mkdir(name); cd(name);
    [X, sampleIds] = projects(name);
    count = count + run_page(page{1}, X, sampleIds);
    cd(directory);
end
assert(count > 0, 'The pages have no MATLAB example');
fprintf('page_examples: %d examples of %d pages ran\n', count, numel(pages));
end

function count = run_page(page_, X, sampleIds) %#ok<INUSD>
% The blocks of one page share these variables, as in the session of a user.
blocks_ = regexp(strrep(fileread(page_), sprintf('\r'), ''), '(?<=\n)```matlab\n(.*?)\n```', 'tokens');
count = numel(blocks_);
for index_ = 1:count
    code_ = package_folders(blocks_{index_}{1});
    try
        evalc(code_);
    catch err_
        error('nirs4all:testFailed', '%s, MATLAB example %d: %s\n%s', page_, index_, err_.message, code_);
    end
    % What the pages say about these variables.
    if exist('reports', 'var') == 1, assert(numel(reports) > 0 && numel(predictions) > 0 && ischar(raw)); end
    if exist('prediction', 'var') == 1, assert(isequal(prediction.sample_ids(:), sampleIds(:))); end
end
end

function code = package_folders(code)
% Replace `/path/to/<folder>` by the folder of this package.
here = fileparts(mfilename('fullpath')); core = fileparts(here);
code = strrep(code, '/path/to/nirs4all-core/bindings/matlab', core);
code = strrep(code, '''/path/to/nirs4all''', ['''' core '''']);
code = regexprep(code, '[^\n]*/path/to/(nirs4all-methods|dag-ml)/[^\n]*', '');   % packages of other repositories
assert(isempty(strfind(code, '/path/to/')), 'Unknown folder in the example: %s', code); %#ok<STREMP>
end

function [X, sampleIds] = projects(page)
% The projects that a page takes as known: `fruit` and `project`, with a run named batch.1.
data = fileread(fullfile(fileparts(mfilename('fullpath')), 'fixtures', 'workflow_dense.json'));
record = nirs4all.fromNativeJSON(data);
X = record.dataset.sources(1).array.values([4 1 9], :); sampleIds = {'query:4'; 'query:1'; 'query:9'};
name = 'fruit'; if strcmp(page, 'workspace-session-bridge'), name = 'project'; end
nirs4all.nativeWorkspace(name, 'create', struct('project_id', name));
if strcmp(page, 'native_workspace')   % a multimodal run
    recipe = ['{"steps":[{"method_id":"models.regularized.ridge","role":"regressor","params":{"alpha":0.1}}],' ...
        '"candidates":[{}]}'];
    policies = '[{"source_id":"spectra","encoder":"identity","missing_policy":"reject"}]';
    nirs4all.nativeWorkspace(name, 'save_recipe', ['{"name":"save_recipe","recipe_id":"ridge.1","pipeline":' recipe ...
        ',"source_policies":' policies '}']);
    model = nirs4all.runMultimodal(data, recipe, jsondecode(policies), 'runId', 'batch.1');
    model.export('first.json');
    nirs4all.nativeWorkspace(name, 'append', struct('recipe_id', 'ridge.1', 'run_id', 'batch.1', 'artifact', 'first.json'));
else                                  % a closed experiment with its model
    workflow = nirs4all.run(data, 'archive', fullfile(pwd(), 'model.n4a'), 'runId', 'batch.1');
    nirs4all.saveExperiment([workflow.archive '.results'], 'experiment', workflow.archive);
    nirs4all.nativeWorkspace(name, 'import_experiment', struct('artifact', 'experiment'));
end
end

function leave(previous, directory)
cd(previous); rmdir(directory, 's');
end
