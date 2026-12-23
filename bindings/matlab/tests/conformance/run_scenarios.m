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

function [fit, replay, retrain] = observe(plan, plan_text, work, host)
recipe = raw_member(plan_text, 'recipe');
data_text = fileread(plan.data);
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
if strcmp(plan.route, 'host'), error('the Octave SDK has no public function for this recipe'); end
if strcmp(plan.route, 'portable')
    source = optional(plan, 'recipe_file');
    if isempty(source), source = recipe; end
    [~, fit] = nirs4all.runPortablePipeline(source, data_text);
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
model = nirs4all.runPipeline(data_text, recipe, options{:}, folds{:});
fit = model.nativeJson;
if any(strcmp(plan.operations, 'export'))
    archive = fullfile(work, [host '.model.json']);
    model.export(archive);
    model = nirs4all.NativePipeline.load(archive);
end
if any(strcmp(plan.operations, 'retrain'))
    retrained = model.retrain(fileread(plan.retrain_data), options{:});
    retrain = retrained.nativeJson;
end
if any(strcmp(plan.operations, 'predict'))
    query = nirs4all.fromNativeJSON(fileread(plan.query));
    [~, replay] = model.predict(query.x, 'sampleIds', query.sample_ids);
end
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
    status = 'ok'; message = '';
    try
        [fit, replay, retrain] = observe(plan, plan_text, work, host);
    catch err  % A public API refusal is an observation.
        status = 'refused'; message = err.message; fit = 'null'; replay = 'null'; retrain = 'null';
    end
    observation = ['{"schema":"nirs4all.test-observation.v0","scenario":' jsonencode(plan.id) ...
        ',"host":' jsonencode(host) ',"versions":' versions ',"status":' jsonencode(status) ...
        ',"message":' jsonencode(message) ',"fit":' fit ',"replay":' replay ',"retrain":' retrain '}'];
    write_text(fullfile(work, [host '.observation.json']), observation);
end
