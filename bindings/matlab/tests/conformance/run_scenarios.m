% Run the shared nirs4all scenarios through the public Octave package +nirs4all.
%
%   octave-cli -qf run_scenarios.m <output-dir>
%
% Reads each <output-dir>/<id>/plan.json and writes the observation next to it.
% The owner JSON goes into the observation unchanged, and the recipe is the
% exact JSON text of the plan. Nothing is judged here: the verifier of the pack does that. Start it with run.sh.
% NIRS4ALL_MATLAB is the folder of +nirs4all (default: this binding). The Core
% CLI and the Methods library come from their usual environment variables.
1;

function stop = value_end(text, i)
% Index of the last character of the JSON value that starts at text(i).
if text(i) ~= '{' && text(i) ~= '[' && text(i) ~= '"'
    stop = i + regexp(text(i:end), '[,}\]\s]', 'once') - 2;
    return
end
depth = 0;
while true
    c = text(i);
    if c == '"'
        i = i + 1;
        while text(i) ~= '"'
            if text(i) == '\', i = i + 1; end
            i = i + 1;
        end
    elseif c == '{' || c == '['
        depth = depth + 1;
    elseif c == '}' || c == ']'
        depth = depth - 1;
    end
    if depth == 0, stop = i; return; end
    i = i + 1;
end
end

function raw = raw_member(text, key)
% Exact text of a top-level member of a JSON object, without re-encoding.
i = find(text == '{', 1) + 1;
while true
    i = i + regexp(text(i:end), '\S', 'once') - 1;
    stop = value_end(text, i);
    name = jsondecode(text(i:stop));
    i = stop + regexp(text(stop + 1:end), ':', 'once') + 1;
    i = i + regexp(text(i:end), '\S', 'once') - 1;
    stop = value_end(text, i);
    if strcmp(name, key), raw = text(i:stop); return; end
    i = stop + regexp(text(stop + 1:end), ',', 'once') + 1;
end
end

function write_text(path, text)
file = fopen(path, 'w');
fprintf(file, '%s', text);
fclose(file);
end

function value = optional(plan, key)
% Optional plan path, or '' when the scenario does not declare it.
value = '';
if isfield(plan, key) && ischar(plan.(key)), value = plan.(key); end
end

function fit = saved_file(plan, work, host)
% A file of an earlier release: each operation answers with JSON text or refuses.
answers = cell(1, numel(plan.operations));
for i = 1:numel(plan.operations)
    name = plan.operations{i};
    try
        answer = ['{"status":"ok","value":' saved_operation(name, plan, work, host) '}'];
    catch err
        answer = ['{"status":"refused","message":' jsonencode(err.message) '}'];
    end
    answers{i} = [jsonencode(name) ':' answer];
end
fit = ['{' strjoin(answers, ',') '}'];
end

function value = saved_operation(name, plan, work, host)
retrain = strcmp(name, 'retrain');
opening = strcmp(name, 'open');
model_json = 'null';
switch plan.kind
    case {'recipe', 'canonical', 'host'}
        archive = nirs4all.n4aInspect(plan.file);
        value = archive.nativeJson;
        if opening, return; end
        if strcmp(plan.kind, 'recipe')
            members = nirs4all.n4aRead(plan.file, fullfile(work, [host '.members']), 'artifact', 'recipe');
            [~, value] = nirs4all.runPortablePipeline(fileread(members.memberFiles{1}), fileread(plan.data));
            return
        end
        if retrain
            archive = nirs4all.n4aRetrain(archive, plan.data, fullfile(work, [host '.retrained.n4a']));
            model_json = archive.nativeJson;
        end
        prediction = nirs4all.n4aPredict(archive, 'record', plan.query, 'partition', 'test');
        prediction_json = prediction.nativeJson;
    case 'pipeline'
        model = nirs4all.NativePipeline.load(plan.file);
        value = model.nativeJson;
        if opening, return; end
        if retrain, model = model.retrain(fileread(plan.data)); end
        model_json = model.nativeJson;
        query = nirs4all.fromNativeJSON(fileread(plan.query));
        [~, prediction_json] = model.predict(query.x, 'sampleIds', query.sample_ids);
    case 'multimodal'
        model = nirs4all.NativeMultimodal.load(plan.file);
        value = model.nativeJson;
        if opening, return; end
        if retrain, model = model.retrain(fileread(plan.data)); end
        model_json = model.nativeJson;
        [~, prediction_json] = model.predict(fileread(plan.query));
    case 'roles'
        fitted = fileread(plan.file);
        if opening
            [~, loaded] = nirs4all.roleOperation('apply', ['{"fitted":' fitted '}']);
            value = ['{"envelope":' fitted ',"loaded":' loaded '}'];
            return
        end
        query = fileread(plan.query);
        if retrain
            data = fileread(plan.data);
            request = ['{"recipe":' raw_member(fitted, 'recipe') ',"sample_ids":' raw_member(data, 'sample_ids') ...
                ',"x":' raw_member(data, 'x') ',"labels":' raw_member(data, 'y') '}'];
            [~, fitted] = nirs4all.roleOperation('fit', request);
        end
        [~, prediction_json] = nirs4all.roleOperation('apply', ['{"fitted":' fitted ',"x":' raw_member(query, 'x') '}']);
        prediction_json = ['{"sample_ids":' raw_member(query, 'sample_ids') ',"values":' raw_member(prediction_json, 'values') '}'];
    case 'experiment'
        view = nirs4all.resultView(plan.file);
        value = nirs4all.nativeJSON(struct('score_set', view.score_set, 'predictions', view.predictions));
        return
    otherwise
        if retrain, error('the Octave SDK has no function that retrains a model of a workspace'); end
        workspace = nirs4all.openWorkspace(plan.file);
        if opening
            group = workspace.record('nirs4all.python.run-group.v1', plan.interrupted_run_id);
            [~, run] = nirs4all.nativeWorkspace(plan.file, 'query', struct('run_id', plan.run_id), 'readOnly', true);
            value = ['{"run":' run ',"interrupted":' jsonencode(group) '}'];
            return
        end
        query = nirs4all.fromNativeJSON(fileread(plan.query));
        prediction_json = nirs4all.nativeJSON(workspace.session(plan.run_id).predict(query.x, query.sample_ids));
end
value = ['{"model":' model_json ',"prediction":' prediction_json '}'];
end

function path = record_file(source, path, partition, folds)
% The dataset record of a document {sample_ids, x, y}, with the text of its numbers.
% FOLDS validates each row once.
text = fileread(source);
data = nirs4all.fromNativeJSON(text);
ids = raw_member(text, 'sample_ids'); rows = numel(data.sample_ids);
quoted = @(name) ['"' name '"'];
fold_ids = repmat({'null'}, 1, rows);
for i = 1:numel(folds)
    fold_ids(ismember(data.sample_ids, folds(i).validation_sample_ids)) = {quoted(folds(i).fold_id)};
end
y = '"target_names":[],"y":null';
if isfield(data, 'y')
    y = sprintf('"target_names":["y"],"y":{"dtype":"float64","shape":[%d],"values":%s}', rows, raw_member(text, 'y'));
end
write_text(path, ['{"schema":"nirs4all.dataset.v1","schema_version":1,"origin_ids":' ids ...
    ',"fold_ids":[' strjoin(fold_ids, ',') '],"dataset":{"schema":"nirs4all.multimodal-dataset","schema_version":1,' ...
    '"name":"scenario","sample_ids":' ids ',"groups":null,"sources":[{"name":"spectra","sample_ids":' ids ...
    ',"representation_id":"tabular_numeric","axes":["sample","feature"],"feature_names":null,"axis_units":{},' ...
    '"axis_coordinates":{},"array":{"dtype":"float64","shape":' sprintf('[%d,%d]', rows, size(data.x, 2)) ...
    ',"values":' raw_member(text, 'x') '}}],' y ',"partitions":{"dtype":"<U5","shape":' sprintf('[%d]', rows) ...
    ',"values":[' strjoin(repmat({quoted(partition)}, 1, rows), ',') ']}}}']);
end

function step = native_step(role, token)
% A token {class: "n4m:<method_id>", params} as a step of a native recipe.
if ~isfield(token, 'class') || ~strncmp(token.class, 'n4m:', 4)
    error('the Octave SDK has no public function for this recipe');
end
step = struct('method_id', token.class(5:end), 'role', role, 'params', struct());
if isfield(token, 'params'), step.params = token.params; end
end

function value = block(ids, values, keep)
value = struct('sample_ids', {ids(keep)}, 'values', {num2cell(values(keep))});
end

function [fit, replay] = retrained(plan, recipe, work, host)
% A saved model that is retrained: {"pipeline": [...], "retrain": options}, with a list
% of options for several retrains in a row.
recipe = jsondecode(recipe);
if ~isfield(recipe, 'retrain'), error('the Octave SDK has no public function for this recipe'); end
as_cells = @(list) reshape(num2cell(list), 1, []);
tokens = recipe.pipeline; if ~iscell(tokens), tokens = as_cells(tokens); end
steps = cell(1, numel(tokens));
for i = 1:numel(tokens)
    if isfield(tokens{i}, 'model'), steps{i} = native_step('regressor', tokens{i}.model);
    else, steps{i} = native_step('transformer', tokens{i}); end
end
file = @(suffix) fullfile(work, [host '.' suffix]);
folds = jsondecode(fileread(plan.folds)).folds;
model = nirs4all.n4aProduce(record_file(plan.data, file('data.json'), 'train', folds), ...
    struct('steps', {steps}, 'candidates', {{struct()}}), file('n4a'));
outcome = model.trainingOutcome;
average = outcome.oof_averages(1).predictions;
ids = {average.unit_ids.id}; values = average.values(:)';
% Each row is validated once, so its average is the value of its fold.
held = cell(1, numel(folds));
for i = 1:numel(folds)
    held{i} = block(ids, values, ismember(ids, folds(i).validation_sample_ids));
    held{i}.fold_id = folds(i).fold_id;
end
selections = struct2cell(outcome.execution_bundle.selections);
fit = nirs4all.nativeJSON(struct('folds', {held}, 'average', block(ids, values, true(size(ids))), ...
    'rmse', selections{1}.selected_score));
data = record_file(plan.retrain_data, file('retrain.json'), 'train', []);
options = recipe.retrain; if ~iscell(options), options = as_cells(options); end
for i = 1:numel(options)
    arguments = {'mode', options{i}.mode};
    if isfield(options{i}, 'new_model')
        arguments = [arguments {'newModel', native_step('regressor', options{i}.new_model)}];
    end
    model = nirs4all.n4aRetrain(model, data, file(sprintf('retrained.%d.n4a', i)), arguments{:});
end
predicted = nirs4all.n4aPredict(model, 'record', record_file(plan.query, file('query.json'), 'test', []), ...
    'partition', 'test');
replay = nirs4all.nativeJSON(block(reshape(cellstr(predicted.sampleIds), 1, []), predicted.values(:)', ...
    true(1, numel(predicted.values))));
end

function text = dataset_text(plan)
% The dataset, read from the files of the scenario when it has some.
files = optional(plan, 'dataset_files');
if isempty(files), text = fileread(plan.data); return; end
[~, answer] = nirs4all.workflowCli('', 'dataset-read', jsonencode(struct('input', files)), struct());
text = raw_member(answer, 'dataset');
end

function [fit, replay, retrain] = observe(plan, plan_text, work, host)
if strcmp(plan.route, 'archive')
    fit = saved_file(plan, work, host); replay = 'null'; retrain = 'null';
    return
end
recipe = raw_member(plan_text, 'recipe');
data_text = dataset_text(plan);
replay = 'null'; retrain = 'null';
options = {};
if ~isempty(optional(plan, 'operands'))
    options = {'operands', nirs4all.fromNativeJSON(fileread(plan.operands))};
end
if strcmp(plan.route, 'fold-cv')
    % runPipeline takes a fold list as `folds`, for catalog models. This route asks for a model of the host.
    nirs4all.runPipeline(data_text, recipe, 'foldSet', jsondecode(fileread(plan.folds)));
    error('this route has no Octave function');
end
if strcmp(plan.route, 'host')
    [fit, replay] = retrained(plan, recipe, work, host);
    return
end
if strcmp(plan.route, 'portable')
    source = optional(plan, 'recipe_file');
    if isempty(source), source = recipe; end
    [~, fit] = nirs4all.runPortablePipeline(source, data_text);
    return
end
if strcmp(plan.route, 'conformal-rows')
    calibration = nirs4all.calibratePredictions(raw_member(data_text, 'calibration'), recipe);
    fit = calibration.native_json;
    [~, replay] = nirs4all.applyCalibration(calibration, raw_member(data_text, 'query'));
    return
end
if strcmp(plan.route, 'native-conformal')
    o = jsondecode(recipe);
    archive = fullfile(work, [host '.n4a']);
    calibrated = fullfile(work, [host '.calibrated.n4a']);
    workflow = nirs4all.run(data_text, 'components', o.components, 'preprocessing', o.preprocessing, 'archive', archive);
    receipt = nirs4all.calibrate(workflow, fileread(plan.calibration), 'coverages', o.coverages, ...
        'smallSamplePolicy', o.small_sample_policy, 'archive', calibrated);
    fit = ['{"calibration":' receipt.native_json];
    if any(strcmp(plan.operations, 'predict'))
        model = nirs4all.loadCalibrated(calibrated);
        query = nirs4all.fromNativeJSON(fileread(plan.query));
        prediction = nirs4all.predictCalibrated(model, query.x, query.sample_ids);
        fit = [fit ',"prediction":' prediction.native_json];
        if any(strcmp(plan.operations, 'metrics'))
            [~, metrics] = nirs4all.conformalMetrics(model, prediction, query.y, query.sample_ids);
            reversed = 'accepted';
            try
                nirs4all.conformalMetrics(model, prediction, query.y, flipud(query.sample_ids));
            catch err
                reversed = err.message;
            end
            fit = [fit ',"metrics":' metrics ',"reversed_truth_refusal":' jsonencode(reversed)];
        end
    end
    fit = [fit '}'];
    return
end
if strcmp(plan.route, 'native-tune')
    o = jsondecode(recipe);
    model = nirs4all.tune(data_text, 'trials', o.trials, 'seed', o.seed, 'metric', o.metric, ...
        'archive', fullfile(work, [host '.n4a']));
    fit = model.native_json;
    if any(strcmp(plan.operations, 'predict'))
        query = nirs4all.fromNativeJSON(fileread(plan.query));
        [~, replay] = nirs4all.predict(model, query.x, 'sampleIds', query.sample_ids);
    end
    return
end
if strcmp(plan.route, 'native-multimodal')
    policies = jsondecode(raw_member(recipe, 'source_policies'));
    model = nirs4all.runMultimodal(data_text, raw_member(recipe, 'pipeline'), policies);
    fit = model.nativeJson;
    if any(strcmp(plan.operations, 'export'))
        archive = fullfile(work, [host '.model.json']);
        model.export(archive);
        model = nirs4all.NativeMultimodal.load(archive);
    end
    if any(strcmp(plan.operations, 'retrain'))
        retrained = model.retrain(fileread(plan.retrain_data));
        retrain = retrained.nativeJson;
    end
    if any(strcmp(plan.operations, 'predict'))
        [~, replay] = model.predict(fileread(plan.query_record));
    end
    return
end
if ~any(strcmp(plan.route, {'native', 'native-stack'})), error('unknown route %s', plan.route); end
folds = {};
if ~isempty(optional(plan, 'folds')), folds = {'folds', jsondecode(fileread(plan.folds)).folds}; end
% The Octave API detects a stack recipe from its content.
shared = any(strcmp(plan.operations, 'workspace'));
own = fullfile(work, [host '.workspace']);
if shared, options = [options {'workspace', own}]; end
model = nirs4all.runPipeline(data_text, recipe, options{:}, folds{:});
fit = model.nativeJson;
if shared
    nirs4all.nativeWorkspace(own, 'save_recipe', ['{"name":"save_recipe","recipe_id":"shared","pipeline":' recipe '}']);
    found = glob(fullfile(work, '*.workspace'));
    parts = cell(1, numel(found));
    for i = 1:numel(found)
        [~, writer] = fileparts(found{i});
        parts{i} = [jsonencode(writer) ':' read_workspace(found{i})];
    end
    replay = ['{' strjoin(parts, ',') '}'];
    return
end
if any(strcmp(plan.operations, 'export'))
    archive = fullfile(work, [host '.model.json']);
    model.export(archive);
    model = nirs4all.NativePipeline.load(archive);
end
if any(strcmp(plan.operations, 'retrain'))
    retrained = model.retrain(fileread(plan.retrain_data), options{:});
    retrain = retrained.nativeJson;
end
if any(strcmp(plan.operations, 'predict')) && ~isempty(optional(plan, 'query_record'))
    [~, replay] = model.predict([], 'dataset', fileread(plan.query_record));
elseif any(strcmp(plan.operations, 'predict'))
    query = nirs4all.fromNativeJSON(fileread(plan.query));
    metadata = {};
    if isfield(query, 'metadata'), metadata = {'metadata', query.metadata}; end
    [~, replay] = model.predict(query.x, 'sampleIds', query.sample_ids, metadata{:});
end
end

function text = read_workspace(folder)
% What a workspace holds, whichever language wrote it: its catalog, its run and its recipe.
[list, catalog] = nirs4all.nativeWorkspace(folder, 'list', struct(), 'readOnly', true);
run = list.result.runs;
if iscell(run), run = run{1}; end
[~, results] = nirs4all.nativeWorkspace(folder, 'query', struct('run_id', run(1).run_id), 'readOnly', true);
[~, recipe] = nirs4all.nativeWorkspace(folder, 'read_recipe', struct('recipe_id', 'shared'), 'readOnly', true);
text = ['{"catalog":' raw_member(catalog, 'result') ',"results":' raw_member(results, 'result') ...
    ',"recipe":' raw_member(recipe, 'result') '}'];
end

host = 'octave';
output = make_absolute_filename(argv(){1});
warning('off', 'Octave:shadowed-function');
package = getenv('NIRS4ALL_MATLAB');
if isempty(package), package = fullfile(fileparts(mfilename('fullpath')), '..', '..'); end
addpath(package);
versions = nirs4all.nativeJSON(struct('octave', version()));

for path = sort(glob(fullfile(output, '*', 'plan.json'))).'
    work = fileparts(path{1});
    plan_text = fileread(path{1});
    plan = jsondecode(plan_text);
    status = 'ok'; message = ''; dataset = '';
    try
        [fit, replay, retrain] = observe(plan, plan_text, work, host);
        if ~isempty(optional(plan, 'dataset_files')), dataset = [',"dataset":' dataset_text(plan)]; end
    catch err  % A public API refusal is an observation.
        status = 'refused'; message = err.message; fit = 'null'; replay = 'null'; retrain = 'null';
    end
    observation = ['{"schema":"nirs4all.test-observation.v0","scenario":' jsonencode(plan.id) ...
        ',"host":' jsonencode(host) ',"versions":' versions ',"status":' jsonencode(status) ...
        ',"message":' jsonencode(message) ',"fit":' fit ',"replay":' replay ',"retrain":' retrain dataset '}'];
    write_text(fullfile(work, [host '.observation.json']), observation);
end
