function native_suite()
% Run every native test that needs only NIRS4ALL_CORE_CLI and N4M_LIBRARY_PATH.
here = fileparts(mfilename('fullpath')); addpath(fullfile(here, '..')); addpath(here);
directory = tempname(); mkdir(directory);
cleanup = onCleanup(@() rmdir(directory, 's')); %#ok<NASGU>
names = {'procedure_charts_native', 'catalog_native', 'native_sdk', 'native_runtime', 'workflow_native', 'pipeline_functions', ...
    'tuning_native', 'result_view', 'workspace_sdk', 'workspace_experiment', 'masked_predictions', ...
    'conformal_sdk', 'workspace_score_summaries', 'workspace_retained_inputs', 'multimodal_content_sdk', 'page_examples', ...
    'numerical_procedure', 'json_exact', 'pipeline_document', 'portable_count_refusal', 'portable_owner_contract'};
% Inputs that some tests read from an environment variable. A variable that is
% already set keeps its value.
provide('NIRS4ALL_TUNING_DATASET', @() fullfile(here, 'fixtures', 'workflow_dense.json'));
provide('NIRS4ALL_EXPERIMENT_FIXTURE', @() experiment_fixture(directory));
provide('NIRS4ALL_BLOCK5_FIXTURE', @() calibrationFiles(directory));
% These files are written by another SDK only.
if exist(fullfile(getenv('NIRS4ALL_BLOCK5_FIXTURE'), 'shared-robustness.json'), 'file') == 2
    names{end+1} = 'conformal_native';
end
% These three read files of the Rust tests of Core.
opaque = fullfile(here, '..', '..', 'rust', 'nirs4all', 'tests', 'parity', 'fixtures', 'n4a_host_opaque_v1');
if exist(opaque, 'dir') == 7, provide('NIRS4ALL_N4A_HOST_FIXTURE_DIR', @() opaque); end
if exist(fileparts(opaque), 'dir') == 7, names{end+1} = 'smoke'; end
if ~isempty(getenv('NIRS4ALL_N4A_HOST_FIXTURE_DIR')), names{end+1} = 'n4a_exchange'; end
if ~isempty(getenv('NIRS4ALL_N4A_FIXTURE_DIR')), names{end+1} = 'n4a_canonical'; end
failed = names(~cellfun(@(name) execute(@() run(fullfile(here, [name '.m'])), name), names));
% The four-source predictor runs in the Methods MEX files.
if ~isempty(getenv('NIRS4ALL_METHODS_MATLAB')), addpath(getenv('NIRS4ALL_METHODS_MATLAB')); end
mex = strsplit(path(), pathsep());
if any(cellfun(@(folder) ~isempty(dir(fullfile(folder, '+n4m', 'n4m_multimodal_pipeline_mex.*'))), mex))
    names(end+1:end+2) = {'multimodal_sdk', 'public_multimodal_native'};
    calls = {@multimodal_sdk, @() public_multimodal_native(multimodalFiles(directory), getenv('NIRS4ALL_CORE_CLI'))};
    failed = [failed, names(find(~cellfun(@execute, calls, names(end-1:end))) + numel(names) - 2)];
end
if ~isempty(failed), error('nirs4all:testFailed', 'native_suite: failed: %s', strjoin(failed, ', ')); end
fprintf('native_suite: %d files passed\n', numel(names));
end

function passed = execute(call, name)
passed = true;   % the call has its own scope: scripts reuse variable names
try
    call();
catch err
    passed = false; fprintf('FAIL %s: %s\n', name, err.message);
end
end

function provide(name, value)
if isempty(getenv(name)), setenv(name, value()); end
end

function directory = calibrationFiles(directory)
[record, X, truth] = calibration_fixture();
write(fullfile(directory, 'dataset-calibration.json'), record);
ids = arrayfun(@(i) sprintf('independent.%d', i), 1:numel(truth), 'UniformOutput', false);
write(fullfile(directory, 'independent.json'), ...
    nirs4all.nativeJSON(struct('x', X, 'y', truth, 'sample_ids', {ids})));
end

function directory = multimodalFiles(directory)
cli = getenv('NIRS4ALL_CORE_CLI'); multimodal_fixture(directory);
model = nirs4all.MultimodalPredictor.fit(jsondecode(fileread(fullfile(directory, 'recipe.json'))), ...
    fullfile(directory, 'train.json'), cli);
model.export(fullfile(directory, 'predictor.json')); model.close();
end

function write(path, text)
fid = fopen(path, 'wb'); assert(fid >= 0);
fwrite(fid, unicode2native(text, 'UTF-8'), 'uint8'); fclose(fid);
end
