% Run the shared nirs4all scenarios through the public Octave package +nirs4all.
%
%   octave-cli -qf run_scenarios.m <output-dir>
%
% Reads each <output-dir>/<id>/plan.json and writes the observation next to it. The owner JSON goes into the
% observation unchanged, and a complete recipe is the exact JSON text of the plan. Nothing is judged here:
% the verifier of the pack does that. Start it with run.sh.
1;

function text = read(path), text = fileread(path); end
function value = json(path), value = nirs4all.internal.fromJSON(fileread(path)); end
function text = member(text, name), text = nirs4all.internal.member(text, name); end
function list = cells(value), list = nirs4all.internal.cells(value); end
function text = object(varargin), text = nirs4all.internal.object(varargin{:}); end
function text = owner(result), text = nirs4all.native_json(result); end
function answer = asks(plan, name), answer = any(strcmp(plan.operations, name)); end

function answer = given(plan, name)
answer = isfield(plan, name) && ~isempty(plan.(name));
end

function id = digest(), id = getenv('N4M_EXPECTED_LIBRARY_SHA256'); end
function path = methods_library(), path = getenv('N4M_LIBRARY_PATH'); end

% A file of an earlier release: each operation answers with JSON text or refuses.
function fit = saved_file(plan, work)
answers = {};
for name = cells(plan.operations)
    try
        answer = ['{"status":"ok","value":' saved_operation(name{1}, plan, work) '}'];
    catch err
        answer = ['{"status":"refused","message":' jsonencode(err.message) '}'];
    end
    answers = [answers {name{1}, answer}]; %#ok<AGROW>
end
fit = object(answers{:});
end

function value = saved_operation(name, plan, work)
file = plan.file; opening = strcmp(name, 'open'); retrain = strcmp(name, 'retrain'); model = 'null';
path = @(suffix) fullfile(work, ['octave.' suffix]);
switch plan.kind
    case {'recipe', 'canonical'}
        if opening, value = owner(nirs4all.inspect_n4a(file)); return; end
        if strcmp(plan.kind, 'recipe')
            nirs4all.command('n4a-read', struct('archive', file, 'directory', path('members'), 'artifact', 'recipe'));
            found = glob(fullfile(path('members'), 'member*')); value = portable(read(found{1}), read(plan.data));
            return
        end
        native = struct('methods_library', methods_library(), 'methods_library_sha256', digest(), 'expected_archive_sha256', plan.sha256);
        if retrain
            flags = native; flags.archive = file; flags.input = plan.data; flags.destination = path('retrained.n4a');
            flags.run_id = 'run:retrain'; flags.container_id = 'retrain';
            fresh = nirs4all.command('n4a-retrain', flags); model = owner(fresh);
            file = flags.destination; native.expected_archive_sha256 = fresh.archive_sha256;
        end
        flags = native; flags.archive = file; flags.entrypoint = 'predict-external'; flags.input = plan.query;
        flags.source_id = 'spectra'; flags.partition = 'test'; flags.request_id = 'request'; flags.run_id = 'run:predict';
        prediction = nirs4all.command('n4a-predict', flags);
    case {'pipeline', 'multimodal', 'host', 'workspace', 'experiment'}
        if opening && strcmp(plan.kind, 'host'), value = owner(nirs4all.inspect_n4a(file)); return; end
        if opening && strcmp(plan.kind, 'experiment'), value = owner(nirs4all.open_experiment(file)); return; end
        if strcmp(plan.kind, 'workspace')
            if opening, value = stored(file); return; end
            loaded = nirs4all.model(nirs4all.open_workspace(file), plan.run_id);
        else
            loaded = nirs4all.load_model(file);
        end
        if opening, value = owner(loaded); return; end
        if retrain, loaded = nirs4all.retrain(loaded, read(plan.data)); end
        model = owner(loaded);
        rows = read(plan.query); query = json(plan.query);
        if isfield(query, 'x'), rows = struct('X', query.x, 'sample_ids', {query.sample_ids}); end
        prediction = nirs4all.predict(loaded, rows);
    case 'roles'
        fitted = read(file);
        if opening
            [~, loaded] = nirs4all.command('role-apply', library_only(), object('fitted', fitted));
            value = object('envelope', fitted, 'loaded', loaded); return
        end
        query = read(plan.query);
        if retrain
            data = read(plan.data);
            [~, fitted] = nirs4all.command('role-fit', library_only(), object('recipe', member(fitted, 'recipe'), ...
                'sample_ids', member(data, 'sample_ids'), 'x', member(data, 'x'), 'labels', member(data, 'y')));
        end
        [~, applied] = nirs4all.command('role-apply', library_only(), object('fitted', fitted, 'x', member(query, 'x')));
        value = object('model', model, 'prediction', object('sample_ids', member(query, 'sample_ids'), 'values', member(applied, 'values')));
        return
    otherwise
        error('this file is of an engine that Octave does not have any more');
end
value = object('model', model, 'prediction', owner(prediction));
end

function flags = library_only(), flags = struct('methods_library', methods_library()); end

% A holdout recipe goes to its own command of Core, as in the other languages.
function text = portable(recipe, dataset)
plan = nirs4all.command('portable-pipeline-plan', struct(), object('schema_version', '1', 'definition', recipe));
request = object('schema_version', '1', 'definition', recipe, 'profile', jsonencode(plan.profile), 'dataset', dataset);
text = owner(nirs4all.command('portable-pipeline-run', library_only(), request));
end

% The rows of a document {x, y, sample_ids}, with the partition of each one.
function data = rows_of(path)
source = json(path); data = struct('X', source.x, 'y', source.y, 'sample_ids', {source.sample_ids}); n = numel(source.sample_ids);
if isfield(source, 'metadata'), data.metadata = source.metadata; end
if isfield(source, 'aggregate'), data.aggregate = source.aggregate; end
if isfield(source, 'train_rows'), data.partition = [repmat({'train'}, 1, source.train_rows) repmat({'test'}, 1, n - source.train_rows)]; end
end

function text = block(row, varargin)
import_list = @nirs4all.internal.list;
text = object(varargin{:}, 'sample_ids', import_list(row.sample_ids), 'values', import_list(row.y_pred));
end

% A recipe of the user: {"pipeline": [...], "run": options, "retrain": options}, where a list of options is for
% several retrains in a row; or one model on declared folds.
function [fit, replay] = user_run(plan, recipe, work)
data = rows_of(plan.data); folds = cells(getfield(json(plan.folds), 'folds')); options = {}; replay = 'null'; %#ok<GFLD>
if isempty(member(recipe, 'method_id'))
    steps = member(recipe, 'pipeline'); run = member(recipe, 'run'); if ~isempty(run), options = option_pairs(run); end
else
    steps = ['[' object('model', object('class', jsonencode(['n4m:' jsondecode(member(recipe, 'method_id'))]), 'params', member(recipe, 'params'))) ']'];
end
if isempty(strfind(steps, '"split"')), data.folds = folds; end %#ok<STREMP>
if isfield(plan.recipe, 'dataset_view')
    view = plan.recipe.dataset_view;
    table = nirs4all.dataset(data.X(1:end-2,:), data.y(1:end-2), 'sample_ids', data.sample_ids(1:end-2), 'wavelengths', view.bands);
    table = nirs4all.add_samples(table, data.X(end-1:end,end:-1:1), struct('sample', {data.sample_ids(end-1:end)}), 'wavelengths', flip(view.bands));
    table = nirs4all.add_targets(table, data.y(end-1:end));
    assert(isequal(nirs4all.x(table), data.X) && isequal(nirs4all.y(table), data.y));
    assert(isequal(nirs4all.bands(table, 'nm'), view.bands));
    data = nirs4all.declare(nirs4all.add_metadata(table, data.metadata), struct('repetition', view.column));
    selected = nirs4all.rows(data, struct(view.column, view.value));
    assert(isequal(selected.sample, view.samples));
end
result = nirs4all.run(steps, data, 'save_artifacts', false, options{:});
best = nirs4all.results(result, 'best');
found = nirs4all.results(result, 'query', 'filters', struct('partition', 'val', 'variant_id', best.cv.variant_id, 'model_name', best.cv.model_name));
names = cellfun(@(row) row.fold_id, found, 'UniformOutput', false);
parts = cellfun(@(fold) block(found{strcmp(names, fold.fold_id)}, 'fold_id', jsonencode(fold.fold_id)), folds, 'UniformOutput', false);
average = found{strcmp(names, 'avg')};
fit = object('folds', ['[' strjoin(parts, ',') ']'], 'average', block(average), 'rmse', nirs4all.internal.toJSON(average.val_score));
if ~asks(plan, 'predict'), return; end
file = nirs4all.export(result, fullfile(work, 'octave.n4a')); again = member(recipe, 'retrain'); turns = {};
if ~isempty(again), turns = {again}; if again(1) == '[', turns = nirs4all.internal.parts(again); end, end
for i = 1:numel(turns)
    options = option_pairs(turns{i}); model = nirs4all.retrain(file, rows_of(plan.retrain_data), options{:});
    file = nirs4all.export(model, fullfile(work, sprintf('octave.retrained.%d.n4a', i)));
end
query = json(plan.query); predicted = nirs4all.predict(file, query.x);
predicted.sample_ids = query.sample_ids; replay = block(predicted);
end

% Options as pairs.
function list = option_pairs(text)
values = nirs4all.internal.fromJSON(text, 'makeValidName', false); list = {};
for name = fieldnames(values).'
    list = [list {name{1}, values.(name{1})}]; %#ok<AGROW>
end
end

function list = named(part)
list = {}; keys = {'unit_ids', 'unit_ids'; 'origin_ids', 'origin_ids'; 'groups', 'groups'};
for i = 1:size(keys, 1), if isfield(part, keys{i, 1}), list = [list {keys{i, 2}, part.(keys{i, 1})}]; end, end %#ok<AGROW>
end

function values = truth(part)
values = part.truth;
if iscell(values), values = reshape([values{:}], [], numel(values)).'; end
end

function values = count_calls(X, info)
global nirs4all_calls nirs4all_reverse;
nirs4all_calls = nirs4all_calls + 1;
values = repmat(nirs4all_calls, size(X, 1), 1);
if nirs4all_reverse, values = struct('values', values, 'sample_ids', {info.sample_ids(end:-1:1)}); end
end

function [fit, replay] = dataset_calls(recipe)
r = nirs4all.internal.fromJSON(recipe, 'makeValidName', false);
options = rmfield(r.dataset, {'X', 'y'});
pairs = [fieldnames(options) struct2cell(options)].';
data = nirs4all.dataset(r.dataset.X, r.dataset.y, pairs{:});
answers = {};
for item = cells(r.steps)
    step = item{1}; args = step.args;
    if strcmp(step.first, 'prediction')
        run = nirs4all.run(member(recipe, 'pipeline'), data, 'save_artifacts', false, 'save_charts', false);
        best = nirs4all.results(run, 'best');
        replay = nirs4all.internal.toJSON(best.cv.rank_score);
        args.prediction = nirs4all.predict(run, args.prediction);
    end
    inputs = struct2cell(args).';
    if strcmp(step.call, 'chart'), inputs = [inputs {'dataset', data}]; end
    if strcmp(step.first, 'raw')
        keys = fieldnames(args);
        options = [keys(3:end) inputs(3:end).'].';
        inputs = [inputs(1:2) options(:).'];
    end
    if strcmp(step.first, 'data'), inputs = [{data} inputs]; end
    if strcmp(step.first, 'datasets'), inputs = [{{data}} inputs]; end
    value = feval(['nirs4all.' step.call], inputs{:});
    if ~isfield(step, 'answer'), data = value; continue; end
    if isfield(step, 'fields') && isfield(value, 'native_json')
        % Keep missing ratios and deviations as JSON null.
        [texts, keys] = nirs4all.internal.parts(owner(value));
        keep = ismember(keys, step.fields);
        pairs = [keys(keep); texts(keep)];
        answers = [answers {step.answer, object(pairs{:})}]; %#ok<AGROW>
        continue
    end
    if isfield(step, 'fields'), value = rmfield(value, setdiff(fieldnames(value), step.fields)); end
    if isfield(value, 'position'), value.position = value.position - 1; end
    if strcmp(step.result, 'Datasets')
        changed = jsondecode(value{1});
        value = changed.dataset.sources(1).array.values;
    elseif strcmp(step.result, 'Variants')
        value = arrayfun(@(plan) structfun(@(choice) choice.value, plan.choices, 'UniformOutput', false), value, 'UniformOutput', false);
    end
    if strcmp(step.result, 'Targets')
        text = nirs4all.internal.matrixJSON(value);
    elseif strcmp(step.first, 'prediction') && isempty(value)
        text = 'null';
    elseif isfield(value, 'position') || strcmp(step.result, 'Table')
        text = nirs4all.internal.metadataText(value);
    elseif isfield(value, 'how')
        text = object('values', jsonencode(value.values), 'how', object('method', jsonencode(value.how.method), 'classes', nirs4all.internal.list(value.how.classes)));
    elseif iscell(value)
        text = nirs4all.internal.list(value);
    else
        text = jsonencode(value);
    end
    answers = [answers {step.answer, text}]; %#ok<AGROW>
end
fit = object(answers{:});
end

function [fit, replay, retrain, dataset] = observe(plan, plan_text, work)
replay = 'null'; retrain = 'null'; dataset = ''; recipe = member(plan_text, 'recipe');
if strcmp(plan.route, 'archive'), fit = saved_file(plan, work); return; end
if any(strcmp(plan.route, {'host', 'fold-cv'})), [fit, replay] = user_run(plan, recipe, work); return; end
if strcmp(plan.route, 'dataset-calls'), [fit, replay] = dataset_calls(recipe); return; end
if strcmp(plan.route, 'importance')
    spec = plan.recipe; profiles = struct();
    data = nirs4all.dataset(spec.x, spec.y, 'sample_ids', spec.sample_ids);
    model = nirs4all.run(member(recipe, 'pipeline'), data, 'save_artifacts', false, 'save_charts', false);
    for k = 1:numel(spec.methods)
        name = spec.methods{k};
        why = nirs4all.explain(model, data, 'method', name);
        profiles.(name) = why.values;
    end
    fit = jsonencode(profiles); return
end
if strcmp(plan.route, 'workspace-rows')
    spec = plan.recipe; train = {}; scores = {};
    for name = fieldnames(spec.targets).'
        train{end+1} = nirs4all.dataset(spec.x, spec.targets.(name{1}), 'name', name{1}, 'sample_ids', spec.sample_ids);
    end
    query = spec.query; data = nirs4all.dataset(query.x, query.y, 'sample_ids', query.sample_ids);
    folder = fullfile(work, 'octave.workspace');
    nirs4all.run(member(recipe, 'pipeline'), train, 'refit', spec.refit, 'workspace_path', folder, 'save_charts', false);
    space = nirs4all.open_workspace(folder);
    rows = nirs4all.results(space, 'top', 'group_by', 'dataset');
    for k = 1:numel(rows)
        row = rows{k}; model = nirs4all.model(space, row);
        key = [row.dataset num2str(row.params.alpha)];
        path = nirs4all.export(model, fullfile(work, ['octave.' key '.n4a']));
        predicted = nirs4all.predict(model, data); loaded = nirs4all.predict(nirs4all.load_model(path), data);
        why = nirs4all.explain(model, data, 'method', 'exact');
        cal = nirs4all.calibrate(model, data, 'coverages', .5); groups = fieldnames(cal.calibrators);
        report = nirs4all.robustness(model, data);
        again = nirs4all.predict(nirs4all.retrain(model, data, 'mode', 'transfer'), data);
        values = [predicted.y_pred(1), loaded.y_pred(1), why.prediction(1), cal.calibrators.(groups{1}).radii.value, ...
                  report.reference.metrics.metrics.rmse, again.y_pred(1)];
        scores = [scores {key,jsonencode(values)}];
    end
    fit = object(scores{:}); return
end
if strcmp(plan.route, 'dataset-records')
    records = {}; scores = {};
    for key = fieldnames(plan.recipe.cases).'
        entry = plan.recipe.cases.(key{1}); args = {};
        if isfield(entry, 'options'), args = [fieldnames(entry.options) struct2cell(entry.options)].'; end
        X = plan.recipe.x; y = plan.recipe.y;
        if isfield(entry, 'targets'), y = entry.targets; end
        if isfield(entry, 'typed'), X = int32(X); end
        if isfield(entry, 'integer64')
            ids = entry.options.sample_ids;
            numbers = zeros(1, numel(ids), 'int64');
            for i = 1:numel(ids)
                for digit = ids{i}, numbers(i) = 10 * numbers(i) + int64(digit - '0'); end
            end
            args{2} = numbers;
        end
        if isfield(entry, 'columns')
            if exist('array2table', 'file')
                X = array2table(X, 'VariableNames', arrayfun(@num2str, entry.columns, 'UniformOutput', false));
            else
                args = {'wavelengths', entry.columns};
            end
        end
        try
            if isfield(entry, 'files'), table = nirs4all.dataset(plan.query);
            else, table = nirs4all.dataset(X, y, args{:}); end
        catch err
            records = [records {key{1}, object('refusal', jsonencode(err.message))}];
            continue
        end
        if isfield(entry, 'metadata'), table = nirs4all.add_metadata(table, entry.metadata); end
        if isfield(entry, 'declare'), table = nirs4all.declare(table, entry.declare); end
        if isfield(entry, 'append')
            more = plan.recipe.append;
            table = nirs4all.add_samples(table, more.x, struct('partition','test'), 'feature_names', more.feature_names);
            table = nirs4all.add_targets(table, struct('b',more.b,'a',more.a));
        end
        records = [records {key{1}, nirs4all.internal.datasetText(table)}];
        if asks(plan, 'run')
            if isfield(entry, 'train_file'), rows = nirs4all.dataset(plan.data);
            else, rows = nirs4all.dataset(plan.recipe.train.x, plan.recipe.train.y); end
            quiet = {'save_artifacts',false,'save_charts',false};
            run = nirs4all.run(member(recipe,'pipeline'),rows,'test_data',table,quiet{:});
            tuning = plan.recipe.tuning; tuning.score_data = table;
            tuning.space = containers.Map({'model.alpha'}, {{tuning.space.model_alpha}});
            search = nirs4all.run(plan.recipe.pipeline(2),rows,'tuning',tuning,quiet{:});
            best = nirs4all.results(run,'best');
            cal = nirs4all.calibrate(run,table,'coverages',.5);
            groups = fieldnames(cal.calibrators);
            report = nirs4all.robustness(run,table);
            values = [best.final.test_score, search.run.searches.trials.score, cal.calibrators(1).(groups{1}).radii(1).value, report.reference.metrics(1).metrics.rmse];
            scores = [scores {key{1},jsonencode(values)}];
        end
    end
    if asks(plan, 'run'), replay = object(scores{:}); end
    fit = object(records{:}); return
end
if strcmp(plan.route, 'columns'), fit = owner(nirs4all.pipeline_columns(member(recipe, 'pipeline'), jsondecode(member(recipe, 'columns')))); return; end
data = read(plan.data);
if strcmp(plan.route, 'workspace-record')
    folder = fullfile(work, 'octave.workspace');
    saved = nirs4all.command('recipe-read', struct('input', plan.data));
    id = nirs4all.save_workspace_calibrated_result(folder, saved, 'metadata', plan.recipe.metadata);
    fit = owner(nirs4all.load_workspace_calibrated_result(folder, id)); return
end
if strcmp(plan.route, 'portable')
    if given(plan, 'recipe_file'), [~, recipe] = nirs4all.command('recipe-read', struct('input', plan.recipe_file)); end
    fit = portable(recipe, data); return
end
if strcmp(plan.route, 'dataset') % A file of a user: the recipe holds the options.
    options = jsondecode(recipe); options = [fieldnames(options).'; struct2cell(options).']; %#ok<NASGU>
    said = evalc('table = nirs4all.dataset(plan.data, [], options{:});');
    fit = object('dataset', table.record, 'warnings', nirs4all.internal.list(strtrim(strsplit(said, 'warning: ')(2:end)))); return
end
if strcmp(plan.route, 'native-robustness')
    if asks(plan, 'callback')
        global nirs4all_calls nirs4all_reverse;
        nirs4all_calls = 0; nirs4all_reverse = asks(plan, 'reversed'); model = @count_calls;
    else
        model = nirs4all.run(member(recipe, 'pipeline'), data, 'save_artifacts', false, 'save_charts', false);
    end
    seed = 0; if given(plan.recipe, 'random_state'), seed = plan.recipe.random_state; end
    held = []; if given(plan, 'calibration'), held = struct('data', read(plan.calibration), 'coverages', plan.recipe.coverages); end
    fit = owner(nirs4all.robustness(model, read(plan.query_record), member(recipe, 'scenarios'), ...
        'mode', plan.recipe.mode, 'slice_by', plan.recipe.slice_by, 'calibration', held, 'random_state', seed)); return
end
if strcmp(plan.route, 'conformal-rows')
    source = json(plan.data); o = jsondecode(recipe); options = named(source.calibration);
    if isfield(source.calibration, 'augmented'), options = [options {'augmented', source.calibration.augmented}]; end
    names = {'coverages', 'coverages'; 'multi_target_policy', 'multi_target_policy'; 'small_sample_policy', 'small_sample_policy'; ...
        'unit', 'unit'; 'group_by', 'group_by'; 'classes', 'classes'};
    for i = 1:size(names, 1), if isfield(o, names{i, 1}) && ~isempty(o.(names{i, 1})), options = [options {names{i, 2}, o.(names{i, 1})}]; end, end %#ok<AGROW>
    if isfield(o, 'training_ids'), options = [options {'training_ids', cells(o.training_ids)}]; end
    if isfield(o, 'training_unit_ids'), options = [options {'training_unit_ids', cells(o.training_unit_ids)}]; end
    calibration = nirs4all.calibrate_predictions(truth(source.calibration), source.calibration.predictions, source.calibration.sample_ids, options{:});
    if asks(plan, 'conformal_metrics')
        q = source.query; options = named(q);
        found = nirs4all.predict_calibrated(calibration, q.predictions, 'sample_ids', q.sample_ids, options{:});
        metrics = nirs4all.conformal_metrics(found, truth(q));
        open = arrayfun(@(band) sum(band.lower == -Inf & band.upper == Inf), found.intervals);
        fit = owner(calibration); replay = object('unit_coverage', nirs4all.internal.list(cellfun(@(m) m.unit_coverage, metrics)), ...
            'unbounded', jsonencode(sum(open))); return
    end
    options = named(source.query); if isfield(source.query, 'truth'), options = [options {'y_true', truth(source.query)}]; end
    fit = owner(calibration); replay = owner(nirs4all.apply_calibration(calibration, source.query.predictions, source.query.sample_ids, options{:}));
    return
end
if strcmp(plan.route, 'native-conformal')
    model = nirs4all.run(member(recipe, 'pipeline'), nirs4all.dataset(data), 'save_charts', false, 'save_artifacts', false);
    file = nirs4all.export(model, fullfile(work, 'octave.n4a')); options = jsondecode(recipe);
    archive = fullfile(work, 'octave.calibrated.n4a');
    receipt = nirs4all.calibrate(file, read(plan.calibration), 'coverages', options.coverages, ...
        'small_sample_policy', options.small_sample_policy, 'archive', archive);
    fit = {'calibration', owner(receipt)};
    if asks(plan, 'predict')
        using = struct('archive', archive, 'methods_library', methods_library(), 'run_id', 'run:predict');
        prediction = nirs4all.command('calibrate', using, object('dataset', read(plan.query_record)));
        fit = [fit {'prediction', owner(prediction)}];
        if asks(plan, 'metrics')
            values = json(plan.query);
            measure = @(ids) nirs4all.apply_calibration(archive, prediction.predictions, prediction.sample_ids, ...
                'y_true', values.y(:), 'given_ids', ids);
            fit = [fit {'metrics', owner(measure(values.sample_ids))}]; reversed = 'accepted';
            try, measure(flipud(values.sample_ids(:))); catch err, reversed = err.message; end
            fit = [fit {'reversed_truth_refusal', jsonencode(reversed)}];
        end
    end
    fit = object(fit{:}); return
end
if asks(plan, 'stale')
    opened = nirs4all.create_workspace(fullfile(work, 'octave.workspace'));
    nirs4all.workspace(opened.path, 'save_recipe', 'recipe_id', 'a', 'pipeline', recipe);
    nirs4all.workspace(opened, 'remove_recipe', 'recipe_id', 'a');
end
if given(plan.recipe, 'datasets')
    items = repmat({nirs4all.dataset(data)}, 1, plan.recipe.datasets);
    options = option_pairs(member(recipe, 'run'));
    runs = nirs4all.run(member(recipe, 'pipeline'), items, 'save_artifacts', false, options{:});
    if asks(plan, 'models')
        best = nirs4all.results(runs, 'best'); models = nirs4all.results(runs, 'models');
        keys = cellfun(@(row) row.model_key, models, 'UniformOutput', false);
        diagram = nirs4all.chart('pipeline_diagram', 'result', runs, 'dataset', plan.recipe.chart_dataset);
        replay = object('keys', jsonencode(keys), 'test_missing', jsonencode(isempty(best.final.test_score)), ...
                        'cv', jsonencode(best.cv.rank_score), 'diagram', owner(diagram));
    end
    if asks(plan, 'winner')
        saved = nirs4all.export(runs, fullfile(work, 'octave.winner.json'));
        fit = object('runs', ['[' owner(nirs4all.load_model(saved)) ']']);
    else, fit = owner(runs); end
    return
end
if strcmp(plan.route, 'native-multimodal')
    model = nirs4all.run_multimodal(data, member(recipe, 'pipeline'), jsondecode(member(recipe, 'source_policies'))); more = {};
elseif any(strcmp(plan.route, {'native', 'native-stack'}))
    more = {}; own = fullfile(work, 'octave.workspace'); saved = {'save_artifacts', false};
    if given(plan, 'operands'), more = {'operands', json(plan.operands)}; end
    if given(plan, 'folds'), more = [more {'folds', getfield(json(plan.folds), 'folds')}]; end %#ok<GFLD>
    if asks(plan, 'workspace'), saved = {'workspace_path', own}; end
    if given(plan, 'dataset_files'), data = plan.dataset_files; end
    if given(plan, 'recipe_file'), recipe = plan.recipe_file; end
    if asks(plan, 'preview')
        replay = owner(nirs4all.chart('folds', 'dataset', data, 'pipeline', recipe));
    end
    data = nirs4all.dataset(data, [], more{:}); model = nirs4all.run(recipe, data, 'save_charts', false, saved{:});
    if given(plan, 'dataset_files'), dataset = data.record; end
else
    error('unknown route %s', plan.route);
end
fit = owner(model);
if asks(plan, 'second_names'), nirs4all.transform(model, data, '', 'sample_ids', {'extra'}); end
if asks(plan, 'replacement'), nirs4all.retrain(model, data, 'new_model', plan.recipe.dsl(1)); end
if asks(plan, 'experiment')
    saved = nirs4all.save_experiment(model, fullfile(work, 'octave.experiment'));
    model = nirs4all.load_model(saved.path);
end
if asks(plan, 'renamed')
    path = fullfile(work, 'octave.model.json');
    movefile(nirs4all.export(model, fullfile(work, 'octave.model.n4a')), path);
    model = nirs4all.load_model(path);
end
if asks(plan, 'extra_field')
    request = object('model', fit, 'dataset', data.record, 'extra', 'true');
    nirs4all.command('retrain', struct('methods_library', methods_library(), 'run_id', 'run:again'), request);
end
if asks(plan, 'changed_model')
    saved = nirs4all.save_experiment(model, fullfile(work, 'octave.experiment'));
    file = fopen(saved.model, 'wb'); fwrite(file, 'changed'); fclose(file);
    nirs4all.open_experiment(saved.path);
end
if asks(plan, 'workspace')
    nirs4all.workspace(own, 'save_recipe', 'recipe_id', 'shared', 'pipeline', recipe); parts = {};
    for folder = glob(fullfile(work, '*.workspace')).'
        [~, writer] = fileparts(folder{1}); parts = [parts {writer, stored(folder{1})}]; %#ok<AGROW>
    end
    replay = object(parts{:}); return
end
if asks(plan, 'write'), nirs4all.export(model, fullfile(work, 'octave.n4a')); end
if asks(plan, 'export'), model = nirs4all.load_model(nirs4all.export(model, fullfile(work, 'octave.model.json'))); end
if asks(plan, 'retrain')
    options = {}; if isfield(plan.recipe, 'retrain'), options = option_pairs(member(recipe, 'retrain')); end
    retrain = owner(nirs4all.retrain(model, nirs4all.dataset(read(plan.retrain_data), [], more{:}), options{:}));
end
if ~asks(plan, 'predict'), return; end
if given(plan, 'query_record'), new = read(plan.query_record); else
    query = json(plan.query); new = struct('X', query.x, 'sample_ids', {query.sample_ids});
    if isfield(query, 'metadata'), new.metadata = query.metadata; end
end
replay = owner(nirs4all.predict(model, new));
end

% What a workspace holds, whichever language wrote it: its catalog, its run and its recipe.
function text = stored(folder)
[list, catalog] = nirs4all.workspace(folder, 'list', 'read_only', true); run = cells(list.runs);
[~, results] = nirs4all.workspace(folder, 'query', 'run_id', run{1}.run_id, 'read_only', true);
[~, recipe] = nirs4all.workspace(folder, 'read_recipe', 'recipe_id', 'shared', 'read_only', true);
text = object('catalog', member(catalog, 'result'), 'results', member(results, 'result'), 'recipe', member(recipe, 'result'));
end

output = make_absolute_filename(argv(){1});
warning('off', 'Octave:shadowed-function'); warning('off', 'backtrace');
package = getenv('NIRS4ALL_MATLAB');
if isempty(package), package = fullfile(fileparts(mfilename('fullpath')), '..', '..'); end
addpath(package);

for path = sort(glob(fullfile(output, '*', 'plan.json'))).'
    work = fileparts(path{1}); plan_text = fileread(path{1}); plan = jsondecode(plan_text);
    status = 'ok'; message = '';
    try
        [fit, replay, retrain, dataset] = observe(plan, plan_text, work);
    catch err  % A public API refusal is an observation.
        status = 'refused'; message = err.message; fit = 'null'; replay = 'null'; retrain = 'null'; dataset = '';
    end
    file = fopen(fullfile(work, 'octave.observation.json'), 'w');
    fprintf(file, '%s', object('schema', '"nirs4all.test-observation.v0"', 'scenario', jsonencode(plan.id), 'host', '"octave"', ...
        'versions', object('octave', jsonencode(version())), 'status', jsonencode(status), 'message', jsonencode(message), ...
        'fit', fit, 'replay', replay, 'retrain', retrain, 'dataset', dataset));
    fclose(file);
end
