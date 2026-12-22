function native_suite()
% Run every native test that needs only NIRS4ALL_CORE_CLI and N4M_LIBRARY_PATH.
here = fileparts(mfilename('fullpath'));
names = {'procedure_charts_native', 'catalog_native', 'native_sdk', 'native_runtime', 'workflow_native', ...
    'tuning_native', 'result_view', 'workspace_sdk', 'workspace_experiment', 'masked_predictions'};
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
