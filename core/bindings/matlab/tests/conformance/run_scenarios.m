% Run the shared nirs4all scenarios through the public Octave package +nirs4all.
%
%   octave-cli -qf run_scenarios.m <output-dir> <id>...
%
% Reads each <output-dir>/<id>/plan.json and writes the observation next to it, in the forms of
% core/conformance/README.md. A recipe is the exact JSON text of the plan. Nothing is judged here: the verifier of
% the pack does that. Start it with run.sh.
1;

function text = read(path), text = fileread(path); end
function value = json(path), value = nirs4all.internal.decode(fileread(path)); end
function text = member(text, name), text = nirs4all.internal.member(text, name); end
function found = cells(value), found = nirs4all.internal.cells(value); end
function text = object(varargin), text = nirs4all.internal.object(varargin{:}); end
function text = list(value), text = nirs4all.internal.list(value); end
function text = value_json(value), text = nirs4all.internal.toJSON(value, true); end
function text = owner(result), text = nirs4all.native_json(result); end
function answer = asks(plan, name), answer = any(strcmp(plan.operations, name)); end
function answer = given(plan, name), answer = isfield(plan, name) && ~isempty(plan.(name)); end
function path = file_in(work, suffix), path = fullfile(work, ['octave.' suffix]); end

% The fields of a struct as pairs of a name and a value.
function found = pairs(o), found = reshape([fieldnames(o) struct2cell(o)].', 1, []); end

function result = quietly(recipe, data, varargin)
result = nirs4all.run(recipe, data, 'save_artifacts', false, 'save_charts', false, varargin{:});
end

% The forms of an answer ---------------------------------------------------------------------

function text = table_json(table_)
fields = {};
for name = fieldnames(table_).'
    values = table_.(name{1});
    % This language counts rows from one, and an observation from zero.
    if strcmp(name{1}, 'positions'), values = values - 1; end
    if isfloat(values), values(isinf(values)) = NaN; end
    fields = [fields {name{1}, list(values)}]; %#ok<AGROW>
end
text = object(fields{:});
end

function text = classes_json(classes)
text = 'null'; if ~isempty(classes), text = value_json(classes); end
end

function text = predictions_json(found)
text = object('table', table_json(found.table()), 'classes', classes_json(found.classes));
end

% A call that refuses gives null.
function text = answered(call)
try, text = call(); catch, text = 'null'; end
end

function text = facts_json(models)
texts = cell(1, numel(models));
for k = 1:numel(models)
    model = models(k); names = cellfun(@(target) target.name, model.targets, 'UniformOutput', false);
    texts{k} = object('id', jsonencode(model.id), 'steps', value_json(model.steps), 'params', value_json(model.params), ...
        'targets', list(names), 'classes', classes_json(model.classes));
end
text = ['[' strjoin(texts, ',') ']'];
end

function text = results_json(results, columns)
models = results.models; scans = models.score_on('unit', 'scan');
text = object( ...
    'runs', answered(@() table_json(results.runs)), ...
    'models', answered(@() table_json(models.table('columns', columns))), ...
    'ranking', answered(@() table_json(models.sort().table('columns', {'id', 'rank'}))), ...
    'facts', answered(@() facts_json(models)), ...
    'scores', answered(@() table_json(models.scores('each', {'target', 'fold'}))), ...
    'folds', answered(@() table_json(models.folds())), ...
    'predictions', answered(@() table_json(scans.predictions('partition', {'cv', 'validation', 'test', 'train'}).table())), ...
    'average', answered(@() table_json(scans.predictions('partition', {'cv', 'validation', 'test', 'train'}, 'predictor', 'average').table())), ...
    'fold_samples', answered(@() table_json(results.fold_samples)), ...
    'searches', answered(@() table_json(results.searches)), ...
    'failures', answered(@() table_json(results.failures)), ...
    'provenance', answered(@() table_json(models.provenance())), ...
    'warnings', answered(@() list(results.warnings)));
end

% The rows after the steps of a recipe without a model.
function text = rows_json(block)
held = ''; if isfield(block, 'held_out') && isstruct(block.held_out), held = rows_json(block.held_out); end
text = object('sample_ids', list(block.sample_ids), 'values', nirs4all.internal.matrixJSON(block.values), 'held_out', held);
end

% What a run gives.
function text = run_json(results, columns)
if isempty(results.transformed), text = results_json(results, columns); return; end
blocks = cellfun(@rows_json, results.transformed, 'UniformOutput', false);
text = object('runs', table_json(results.runs), 'transformed', ['[' strjoin(blocks, ',') ']'], 'warnings', list(results.warnings));
end

% What a workspace holds, whichever language wrote it. The recipe is its exact text.
function text = stored(folder, columns)
space = nirs4all.open_workspace(folder);
[~, recipe] = space.ask('read_recipe', 'recipe_id', '"shared"');
text = object('results', results_json(space.results(), columns), 'recipe', member(recipe, 'result'));
end

% The rows of a file: a table of numbers with names, or a dataset record.
function rows = query_of(path)
query = json(path);
if ~isfield(query, 'x'), rows = nirs4all.dataset(read(path)); return; end
rows = struct('X', query.x, 'sample_ids', {query.sample_ids});
if isfield(query, 'metadata'), rows.metadata = query.metadata; end
end

% The routes ---------------------------------------------------------------------------------

function [fit, replay, retrained] = native(plan, recipe, work)
replay = 'null'; retrained = 'null'; given_rows = {};
if given(plan, 'folds'), folds = json(plan.folds); given_rows = {'folds', folds.folds}; end
if given(plan, 'operands'), given_rows = [given_rows {'operands', json(plan.operands)}]; end
if given(plan, 'recipe_file'), recipe = plan.recipe_file; end
if asks(plan, 'stale')
    first = nirs4all.create_workspace(file_in(work, 'workspace')); second = nirs4all.open_workspace(file_in(work, 'workspace'));
    first.save_recipe('a', recipe); second.remove_recipe('a');
end
if given(plan, 'dataset_files'), data = nirs4all.dataset(plan.dataset_files); else, data = nirs4all.dataset(read(plan.data), [], given_rows{:}); end
if given(plan.recipe, 'datasets'), [fit, replay] = several(plan, recipe, work, data); return; end
if asks(plan, 'preview'), replay = owner(nirs4all.chart('folds', 'dataset', data, 'pipeline', recipe)); end
space = ''; if asks(plan, 'workspace'), space = file_in(work, 'workspace'); end
results = nirs4all.run(recipe, data, 'save_charts', false, 'save_artifacts', ~isempty(space), 'workspace_path', space);
fit = results_json(results, plan.columns); model = results;
if asks(plan, 'second_names'), nirs4all.transform(results, data, '', 'sample_ids', {'extra'}); end
if asks(plan, 'replacement'), steps = cells(plan.recipe.dsl); nirs4all.retrain(results, data, 'mode', 'full', 'new_model', steps{1}); end
if asks(plan, 'export'), model = nirs4all.load_model(results.export(file_in(work, 'n4a'))); end
if asks(plan, 'renamed')
    path = file_in(work, 'model.json');
    movefile(results.export(file_in(work, 'model.n4a')), path); model = nirs4all.load_model(path);
end
if asks(plan, 'extra_field')
    flags = struct('archive', results.export(file_in(work, 'model.n4a')), 'methods_library', getenv('N4M_LIBRARY_PATH'), 'run_id', 'run:again', 'destination', file_in(work, 'again'));
    [frame, flags] = nirs4all.internal.sent(data, flags); nirs4all.command('retrain', flags, object('dataset', frame, 'extra', 'true'));
end
if asks(plan, 'save') || asks(plan, 'changed_model')
    folder = results.save(file_in(work, 'results'));
    if asks(plan, 'changed_model')
        for path = [glob(fullfile(folder, 'models', '*')); glob(fullfile(folder, 'models', '*', '*'))].'
            if ~isfolder(path{1}), file = fopen(path{1}, 'wb'); fwrite(file, 'changed'); fclose(file); end
        end
        changed = nirs4all.open_results(folder); changed.best.predict(data);
    end
    model = nirs4all.open_results(folder);
end
if ~isempty(space)
    opened = nirs4all.open_workspace(space); opened.save_recipe('shared', recipe); parts = {};
    for folder = glob(fullfile(work, '*.workspace')).'
        [~, writer] = fileparts(folder{1}); parts = [parts {writer, stored(folder{1}, plan.columns)}]; %#ok<AGROW>
    end
    replay = object(parts{:});
end
if asks(plan, 'retrain')
    options = {}; if given(plan.recipe, 'retrain'), options = pairs(plan.recipe.retrain); end
    again = nirs4all.retrain(model, nirs4all.dataset(read(plan.retrain_data), [], given_rows{:}), options{:});
    retrained = results_json(again, plan.columns);
end
if asks(plan, 'predict')
    path = plan.query; if given(plan, 'query_record'), path = plan.query_record; end
    replay = predictions_json(nirs4all.predict(model, query_of(path)));
end
end

% A call with several copies of the dataset.
function [fit, replay] = several(plan, recipe, work, data)
replay = 'null'; options = pairs(plan.recipe.run);
results = quietly(member(recipe, 'pipeline'), repmat({data}, 1, plan.recipe.datasets), options{:});
if asks(plan, 'export_results')
    results = nirs4all.open_results(results.export(file_in(work, 'results.n4a'), 'contents', 'results'));
end
fit = run_json(results, plan.columns);
if asks(plan, 'diagram'), replay = owner(results.models.filter('dataset', plan.recipe.chart_dataset).chart('pipeline_diagram')); end
end

% The rows of a document {x, y, sample_ids}. With train_rows, the rows after them are test rows.
function data = rows_of(path)
source = json(path); data = struct('X', source.x, 'y', source.y, 'sample_ids', {source.sample_ids}); n = numel(source.sample_ids);
if isfield(source, 'metadata'), data.metadata = source.metadata; end
if isfield(source, 'aggregate'), data.aggregate = source.aggregate; end
if isfield(source, 'train_rows'), data.partition = [repmat({'train'}, 1, source.train_rows) repmat({'test'}, 1, n - source.train_rows)]; end
end

% The same rows, made in two parts and then edited.
function made = view_of(data, view)
made = nirs4all.dataset(data.X(1:end-2, :), data.y(1:end-2), 'sample_ids', data.sample_ids(1:end-2), 'wavelengths', view.bands);
made = nirs4all.add_samples(made, data.X(end-1:end, end:-1:1), struct('sample', {data.sample_ids(end-1:end)}), 'wavelengths', flip(view.bands));
made = nirs4all.add_targets(made, data.y(end-1:end));
assert(isequal(nirs4all.x(made), data.X) && isequal(nirs4all.y(made), data.y));
assert(isequal(nirs4all.bands(made, 'nm'), view.bands));
made = nirs4all.declare(nirs4all.add_metadata(made, data.metadata), struct('repetition', view.column));
selected = nirs4all.rows(made, struct(view.column, view.value));
assert(isequal(selected.sample, view.samples));
end

% A recipe of the user on arrays: {"pipeline": [...], "run": options, "retrain": options}, where a list of options
% is for several retrains in a row; or one method on declared folds.
function [fit, replay, retrained] = host(plan, recipe, work)
replay = 'null'; retrained = 'null'; data = rows_of(plan.data); options = {};
if strcmp(plan.route, 'fold-cv')
    steps = ['[' object('model', object('class', jsonencode(['n4m:' plan.recipe.method_id]), 'params', member(recipe, 'params'))) ']'];
else
    steps = member(recipe, 'pipeline'); if given(plan.recipe, 'run'), options = pairs(plan.recipe.run); end
end
if isfield(plan.recipe, 'dataset_view'), data = view_of(data, plan.recipe.dataset_view);
elseif isempty(strfind(steps, '"split"')), folds = json(plan.folds); data.folds = cells(folds.folds); end %#ok<STREMP>
results = quietly(steps, data, options{:}); fit = results_json(results, plan.columns);
if asks(plan, 'export'), results = nirs4all.load_model(results.export(file_in(work, 'n4a'))); end
if asks(plan, 'retrain')
    turns = cells(plan.recipe.retrain);
    for i = 1:numel(turns)
        options = pairs(turns{i}); again = nirs4all.retrain(results, rows_of(plan.retrain_data), options{:});
        results = nirs4all.load_model(again.export(file_in(work, sprintf('retrained.%d.n4a', i))));
    end
    % A transfer gives a model alone.
    if isa(again, 'nirs4all.internal.Results'), retrained = results_json(again, plan.columns); end
end
if asks(plan, 'predict'), replay = predictions_json(nirs4all.predict(results, query_of(plan.query))); end
end

% Calls of functions, and of members of the objects that they give.
function fit = calls(plan, recipe, work)
more = {}; if given(plan, 'folds'), folds = json(plan.folds); more = {'folds', folds.folds}; end
data = nirs4all.dataset(read(plan.data), [], more{:}); options = {};
if given(plan.recipe, 'datasets'), data = repmat({data}, 1, plan.recipe.datasets); end
if given(plan.recipe, 'run'), options = pairs(plan.recipe.run); end
kept.results = quietly(member(recipe, 'pipeline'), data, options{:}); answers = {};
for one = cells(plan.recipe.steps)
    step = one{1};
    if isfield(step, 'refusal')
        value = 'accepted'; try, follow(step, kept, plan, work); catch err, value = err.message; end
    else
        value = follow(step, kept, plan, work);
    end
    if isfield(step, 'keep'), kept.(step.keep) = value; end
    if ~isfield(step, 'answer'), continue; end
    if isfield(step, 'refusal'), text = jsonencode(value);
    else
        switch step.result
            case 'Table', text = table_json(value);
            case 'Predictions', text = predictions_json(value);
            case 'Results', text = results_json(value, plan.columns);
            case 'List', text = list(value);
            otherwise, text = value_json(value);
        end
    end
    answers = [answers {step.answer, text}]; %#ok<AGROW>
end
fit = object(answers{:});
end

function value = follow(step, kept, plan, work)
if isfield(step, 'call'), args = arguments(step.args, kept, plan, work); value = feval(['nirs4all.' step.call], args{:}); return; end
value = kept.(step.from);
for link = cells(step.chain)
    if ~isfield(link{1}, 'args'), value = value.(link{1}.name); continue; end
    args = arguments(link{1}.args, kept, plan, work); value = value.(link{1}.name)(args{:});
end
end

% Named arguments in the form of this language: the required ones come first without their names, the others are
% pairs, and the conditions of a filter are pairs too.
function found = arguments(args, kept, plan, work)
found = {};
for name = fieldnames(args).'
    value = args.(name{1});
    if strcmp(name{1}, 'conditions'), found = [found pairs(value)]; continue; end %#ok<AGROW>
    if isfield(value, 'kept'), value = kept.(value.kept);
    elseif isfield(value, 'file'), value = file_in(work, value.file);
    elseif isfield(value, 'input'), value = query_of(plan.(value.input)); end
    if ~any(strcmp(name{1}, {'data', 'n', 'path', 'predicted', 'predictions', 'values'})), found = [found name]; end %#ok<AGROW>
    found = [found {value}]; %#ok<AGROW>
end
end

% A file that another host wrote: each operation answers or refuses.
function fit = archive(plan)
answers = {};
for name = cells(plan.operations)
    try
        answer = object('status', '"ok"', 'value', archive_operation(name{1}, plan));
    catch err
        answer = object('status', '"refused"', 'message', jsonencode(err.message));
    end
    answers = [answers {name{1}, answer}]; %#ok<AGROW>
end
fit = object(answers{:});
end

function text = archive_operation(name, plan)
if strcmp(name, 'predict')
    if isfolder(plan.file), opened = nirs4all.open_results(plan.file); model = opened.best; else, model = nirs4all.load_model(plan.file); end
    text = predictions_json(model.predict(query_of(plan.query)));
elseif strcmp(plan.kind, 'host'), text = owner(nirs4all.inspect_n4a(plan.file));
elseif strcmp(plan.kind, 'workspace'), text = stored(plan.file, plan.columns);
else, text = results_json(nirs4all.open_results(plan.file), plan.columns); end
end

function [fit, replay] = dataset_calls(plan, recipe)
r = plan.recipe; options = pairs(rmfield(r.dataset, {'X', 'y'}));
data = nirs4all.dataset(r.dataset.X, r.dataset.y, options{:}); answers = {};
for item = cells(r.steps)
    step = item{1}; args = step.args; inputs = struct2cell(args).';
    if strcmp(step.call, 'chart'), inputs = [inputs {'dataset', data}]; end
    if strcmp(step.first, 'raw'), options = pairs(args); inputs = [inputs(1:2) options(5:end)]; end
    if strcmp(step.first, 'data'), inputs = [{data} inputs]; end
    if strcmp(step.first, 'datasets'), inputs = [{{data}} inputs]; end
    value = feval(['nirs4all.' step.call], inputs{:});
    if ~isfield(step, 'answer'), data = value; continue; end
    if isfield(step, 'fields') && isfield(value, 'native_json')
        % Keep missing ratios and deviations as JSON null.
        [texts, names] = nirs4all.internal.parts(owner(value)); keep = ismember(names, step.fields);
        own = [names(keep); texts(keep)]; answers = [answers {step.answer, object(own{:})}]; %#ok<AGROW>
        continue
    end
    if isfield(step, 'fields'), value = rmfield(value, setdiff(fieldnames(value), step.fields)); end
    if isfield(value, 'position'), value.position = value.position - 1; end
    if strcmp(step.result, 'Datasets')
        value = nirs4all.x(value{1});
    elseif strcmp(step.result, 'Variants')
        value = arrayfun(@(one) structfun(@(choice) choice.value, one.choices, 'UniformOutput', false), value, 'UniformOutput', false);
    end
    if strcmp(step.result, 'Targets')
        text = nirs4all.internal.matrixJSON(value);
    elseif isfield(value, 'position') || strcmp(step.result, 'Table')
        text = table_json(value);
    elseif isfield(value, 'how')
        text = object('values', jsonencode(value.values), 'how', object('method', jsonencode(value.how.method), 'classes', list(value.how.classes)));
    elseif iscell(value)
        text = list(value);
    else
        text = jsonencode(value);
    end
    answers = [answers {step.answer, text}]; %#ok<AGROW>
end
fit = object(answers{:}); results = quietly(member(recipe, 'pipeline'), data);
replay = value_json(results.best.score('cv.rmse'));
end

function [fit, replay] = dataset_records(plan, recipe)
records = {}; scores = {}; replay = 'null'; r = plan.recipe;
for key = fieldnames(r.cases).'
    entry = r.cases.(key{1});
    try
        data = case_dataset(plan, entry);
    catch err
        records = [records {key{1}, object('refusal', jsonencode(err.message))}]; %#ok<AGROW>
        continue
    end
    if isfield(entry, 'metadata'), data = nirs4all.add_metadata(data, entry.metadata); end
    if isfield(entry, 'declare'), data = nirs4all.declare(data, entry.declare); end
    if isfield(entry, 'append')
        data = nirs4all.add_samples(data, r.append.x, struct('partition', 'test'), 'feature_names', r.append.feature_names);
        data = nirs4all.add_targets(data, struct('b', r.append.b, 'a', r.append.a));
    end
    records = [records {key{1}, data.record}]; %#ok<AGROW>
    if ~asks(plan, 'run'), continue; end
    if isfield(entry, 'train_file'), rows = nirs4all.dataset(plan.data); else, rows = nirs4all.dataset(r.train.x, r.train.y); end
    results = quietly(member(recipe, 'pipeline'), rows, 'test_data', data);
    tuning = r.tuning; tuning.score_data = data; tuning.space = containers.Map({'model.alpha'}, {{tuning.space.('model.alpha')}});
    steps = cells(r.pipeline); search = quietly(steps(2:end), rows, 'tuning', tuning);
    values = [results.best.score('test.rmse'), search.searches.score, radius(results.calibrate(data, 'coverages', .5)), error_of(results.robustness(data))];
    scores = [scores {key{1}, value_json(values)}]; %#ok<AGROW>
end
fit = object(records{:}); if asks(plan, 'run'), replay = object(scores{:}); end
end

function data = case_dataset(plan, entry)
if isfield(entry, 'files'), data = nirs4all.dataset(plan.query); return; end
X = plan.recipe.x; y = plan.recipe.y; args = {}; if isfield(entry, 'options'), args = pairs(entry.options); end
if isfield(entry, 'targets'), y = entry.targets; end
if isfield(entry, 'typed'), X = int32(X); end
if isfield(entry, 'integer64')
    ids = entry.options.sample_ids; numbers = zeros(1, numel(ids), 'int64');
    for i = 1:numel(ids)
        for digit = ids{i}, numbers(i) = 10 * numbers(i) + int64(digit - '0'); end
    end
    args{2} = numbers;
end
if isfield(entry, 'columns'), args = {'wavelengths', entry.columns}; end
data = nirs4all.dataset(X, y, args{:});
end

function value = radius(calibration)
groups = fieldnames(calibration.calibrators); first = calibration.calibrators(1).(groups{1}); value = first.radii(1).value;
end
function value = error_of(report), value = report.reference.metrics(1).metrics.rmse; end

function fit = importance(plan, recipe)
spec = plan.recipe; profiles = {};
data = nirs4all.dataset(spec.x, spec.y, 'sample_ids', spec.sample_ids); results = quietly(member(recipe, 'pipeline'), data);
for name = cells(spec.methods)
    why = results.explain(data, 'method', name{1}); profiles = [profiles {name{1}, jsonencode(why.values)}]; %#ok<AGROW>
end
fit = object(profiles{:});
end

function fit = workspace_rows(plan, recipe, work)
spec = plan.recipe; query = spec.query; train = {}; scores = {}; folder = file_in(work, 'workspace');
for name = fieldnames(spec.targets).'
    train{end + 1} = nirs4all.dataset(spec.x, spec.targets.(name{1}), 'name', name{1}, 'sample_ids', spec.sample_ids); %#ok<AGROW>
end
data = nirs4all.dataset(query.x, query.y, 'sample_ids', query.sample_ids);
nirs4all.run(member(recipe, 'pipeline'), train, 'refit', spec.refit, 'workspace_path', folder, 'save_charts', false);
space = nirs4all.open_workspace(folder); models = space.results().models;
first = @(model) model.predict(data).predicted(1);
for k = 1:numel(models)
    model = models(k); key = [model.dataset num2str(model.params.alpha)];
    loaded = nirs4all.load_model(model.export(file_in(work, [key '.n4a']))); why = model.explain(data, 'method', 'exact');
    values = [first(model), first(loaded), why.prediction(1), radius(model.calibrate(data, 'coverages', .5)), ...
        error_of(model.robustness(data)), first(model.retrain(data, 'mode', 'transfer'))];
    scores = [scores {key, value_json(values)}]; %#ok<AGROW>
end
fit = object(scores{:});
end

% A file of a user: the recipe holds the options.
function fit = dataset_file(plan)
options = pairs(plan.recipe); %#ok<NASGU>
said = evalc('data = nirs4all.dataset(plan.data, [], options{:});'); said = strsplit(said, 'warning: ');
fit = object('dataset', data.record, 'warnings', list(strtrim(said(2:end))));
end

function fit = workspace_record(plan, work)
folder = file_in(work, 'workspace'); saved = nirs4all.command('recipe-read', struct('input', plan.data));
id = nirs4all.save_workspace_calibrated_result(folder, saved, 'metadata', plan.recipe.metadata);
fit = owner(nirs4all.load_workspace_calibrated_result(folder, id));
end

function fit = robustness(plan, recipe)
global nirs4all_calls nirs4all_reverse;
if asks(plan, 'callback'), nirs4all_calls = 0; nirs4all_reverse = asks(plan, 'reversed'); model = @count_calls;
else, model = quietly(member(recipe, 'pipeline'), read(plan.data)); end
options = {'mode', plan.recipe.mode, 'slice_by', plan.recipe.slice_by};
if given(plan, 'calibration'), options = [options {'calibration', struct('data', read(plan.calibration), 'coverages', plan.recipe.coverages)}]; end
if given(plan.recipe, 'random_state'), options = [options {'random_state', plan.recipe.random_state}]; end
fit = owner(nirs4all.robustness(model, read(plan.query_record), member(recipe, 'scenarios'), options{:}));
end

function values = count_calls(X, info)
global nirs4all_calls nirs4all_reverse;
nirs4all_calls = nirs4all_calls + 1; values = repmat(nirs4all_calls, size(X, 1), 1);
if nirs4all_reverse, values = struct('values', values, 'sample_ids', {info.sample_ids(end:-1:1)}); end
end

function [fit, replay] = conformal_rows(plan)
source = json(plan.data); o = plan.recipe; held = source.calibration; query = source.query; options = named(held, {'unit_ids', 'origin_ids', 'groups', 'augmented'});
options = [options named(o, {'coverages', 'multi_target_policy', 'small_sample_policy', 'unit', 'group_by', 'classes'})];
for name = {'training_ids', 'training_unit_ids'}
    if isfield(o, name{1}), options = [options {name{1}, cells(o.(name{1}))}]; end %#ok<AGROW>
end
calibration = nirs4all.calibrate_predictions(truth(held), held.predictions, held.sample_ids, options{:}); fit = owner(calibration);
if ~asks(plan, 'conformal_metrics')
    options = named(query, {'unit_ids', 'origin_ids', 'groups'}); if isfield(query, 'truth'), options = [options {'y_true', truth(query)}]; end
    replay = owner(nirs4all.apply_calibration(calibration, query.predictions, query.sample_ids, options{:})); return
end
metadata = query.groups; metadata.(o.unit) = query.unit_ids;
targets = arrayfun(@(i) sprintf('y%d', i), 1:size(query.predictions, 2), 'UniformOutput', false);
found = nirs4all.predict_calibrated(calibration, nirs4all.predictions(query.predictions, 'sample_ids', query.sample_ids, 'targets', targets, 'metadata', metadata));
metrics = nirs4all.conformal_metrics(found, truth(query)); limits = found.intervals;
replay = object('unit_coverage', list(cellfun(@(one) one.unit_coverage, metrics)), 'unbounded', jsonencode(sum(limits.lower == -Inf & limits.upper == Inf)));
end

% The fields of a struct that have a value, as pairs.
function found = named(o, names)
found = {};
for name = names, if given(o, name{1}), found = [found {name{1}, o.(name{1})}]; end, end %#ok<AGROW>
end

function values = truth(rows)
values = rows.truth; if iscell(values), values = reshape([values{:}], [], numel(values)).'; end
end

function fit = conformal(plan, recipe)
results = quietly(member(recipe, 'pipeline'), nirs4all.dataset(read(plan.data)));
calibration = results.calibrate(read(plan.calibration), 'coverages', plan.recipe.coverages, 'small_sample_policy', plan.recipe.small_sample_policy);
fit = {'calibration', owner(calibration)};
if asks(plan, 'predict')
    prediction = nirs4all.predict_calibrated(calibration, results.predict(query_of(plan.query_record)));
    fit = [fit {'prediction', table_json(prediction.table())}];
end
if asks(plan, 'metrics')
    query = json(plan.query); y = query.y(:); reversed = 'accepted';
    try
        nirs4all.apply_calibration(calibration, prediction.predicted, prediction.sample_ids, 'y_true', y, 'given_ids', flipud(query.sample_ids(:)));
    catch err
        reversed = err.message;
    end
    fit = [fit {'metrics', value_json(nirs4all.conformal_metrics(prediction, y)), 'reversed_truth_refusal', jsonencode(reversed)}];
end
fit = object(fit{:});
end

function [fit, replay, retrained] = observe(plan, recipe, work)
replay = 'null'; retrained = 'null';
switch plan.route
    case 'native', [fit, replay, retrained] = native(plan, recipe, work);
    case {'host', 'fold-cv'}, [fit, replay, retrained] = host(plan, recipe, work);
    case 'calls', fit = calls(plan, recipe, work);
    case 'archive', fit = archive(plan);
    case 'dataset-calls', [fit, replay] = dataset_calls(plan, recipe);
    case 'dataset-records', [fit, replay] = dataset_records(plan, recipe);
    case 'dataset', fit = dataset_file(plan);
    case 'columns', fit = owner(nirs4all.pipeline_columns(member(recipe, 'pipeline'), plan.recipe.columns));
    case 'importance', fit = importance(plan, recipe);
    case 'workspace-rows', fit = workspace_rows(plan, recipe, work);
    case 'workspace-record', fit = workspace_record(plan, work);
    case 'native-robustness', fit = robustness(plan, recipe);
    case 'conformal-rows', [fit, replay] = conformal_rows(plan);
    case 'native-conformal', fit = conformal(plan, recipe);
    otherwise, error('unknown route %s', plan.route);
end
end

output = make_absolute_filename(argv(){1});
warning('off', 'Octave:shadowed-function'); warning('off', 'backtrace');
package = getenv('NIRS4ALL_MATLAB');
if isempty(package), package = fullfile(fileparts(mfilename('fullpath')), '..', '..'); end
addpath(package);

for id = argv()(2:end).'
    work = fullfile(output, id{1}); plan_text = fileread(fullfile(work, 'plan.json')); plan = nirs4all.internal.decode(plan_text);
    status = 'ok'; message = ''; fit = 'null'; replay = 'null'; retrained = 'null'; dataset = '';
    try
        [fit, replay, retrained] = observe(plan, member(plan_text, 'recipe'), work);
        if given(plan, 'dataset_files'), read_rows = nirs4all.dataset(plan.dataset_files); dataset = read_rows.record; end
    catch err  % A public API refusal is an observation.
        status = 'refused'; message = err.message;
    end
    file = fopen(fullfile(work, 'octave.observation.json'), 'w');
    fprintf(file, '%s', object('schema', '"nirs4all.test-observation.v1"', 'scenario', jsonencode(plan.id), 'host', '"octave"', ...
        'versions', object('octave', jsonencode(version())), 'status', jsonencode(status), 'message', jsonencode(message), ...
        'fit', fit, 'replay', replay, 'retrain', retrained, 'dataset', dataset));
    fclose(file);
end
