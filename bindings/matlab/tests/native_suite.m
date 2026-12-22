function native_suite()
% Run every native test that needs only NIRS4ALL_CORE_CLI and N4M_LIBRARY_PATH.
here = fileparts(mfilename('fullpath'));
names = {'procedure_charts_native', 'catalog_native', 'native_sdk', 'native_runtime', 'workflow_native', ...
    'tuning_native', 'result_view', 'workspace_sdk', 'workspace_experiment', 'masked_predictions', ...
    'conformal_native', 'workspace_score_summaries', 'workspace_retained_inputs', 'public_multimodal_content'};
% The four-source predictor runs in the Methods MEX files.
addpath(fullfile(here, '..'));
if ~isempty(getenv('NIRS4ALL_METHODS_MATLAB')), addpath(getenv('NIRS4ALL_METHODS_MATLAB')); end
mex = strsplit(path(), pathsep());
if any(cellfun(@(folder) ~isempty(dir(fullfile(folder, '+n4m', 'n4m_multimodal_pipeline_mex.*'))), mex))
    names{end+1} = 'public_multimodal';
end
% These two read files written by the Rust tests of Core.
opaque = fullfile(here, '..', '..', 'rust', 'nirs4all', 'tests', 'parity', 'fixtures', 'n4a_host_opaque_v1');
if isempty(getenv('NIRS4ALL_N4A_HOST_FIXTURE_DIR')) && exist(opaque, 'dir') == 7
    setenv('NIRS4ALL_N4A_HOST_FIXTURE_DIR', opaque);
end
if ~isempty(getenv('NIRS4ALL_N4A_HOST_FIXTURE_DIR')), names{end+1} = 'n4a_exchange'; end
if ~isempty(getenv('NIRS4ALL_N4A_FIXTURE_DIR')), names{end+1} = 'n4a_canonical'; end
cellfun(@(name) execute(fullfile(here, [name '.m'])), names);
fprintf('native_suite: %d files passed\n', numel(names));
end

function execute(file)
run(file);   % a separate scope: scripts reuse variable names
end
