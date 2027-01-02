function results = node_battery(declarations, directory, selection)
%NODE_BATTERY Direct call, pipeline and saved model agree for every Methods node.
%   RESULTS = node_battery(DECLARATIONS, DIRECTORY, SELECTION) reads nodes.v0.json,
%   fixtures/ and hosts/octave.json below DECLARATIONS (default: NIRS4ALL_NODE_BATTERY,
%   then conformance/batteries of this checkout). Each case is fitted by the
%   +n4m binding with every declared default, then by nirs4all.run with
%   the case parameters only. nirs4all.export saves this model, and n4a-produce trains another
%   .n4a file; a new process predicts the held-out rows from both files.
%   Out-of-fold values are joined by sample ID. Every comparison is exact unless
%   hosts/octave.json gives a tolerance and its cause.
%
%   DIRECTORY keeps the files (default: a temporary folder). SELECTION is a
%   regular expression on case IDs. Needs NIRS4ALL_CORE_CLI, N4M_LIBRARY_PATH,
%   N4M_EXPECTED_LIBRARY_SHA256, and +nirs4all and a compiled +n4m on the path.
if nargin < 1 || isempty(declarations), declarations = getenv('NIRS4ALL_NODE_BATTERY'); end
if isempty(declarations)
    declarations = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', 'conformance', 'batteries');
end
if nargin < 2 || isempty(directory), directory = tempname(); end
if nargin < 3, selection = '.'; end
if exist(directory, 'dir') ~= 7, mkdir(directory); end
battery = readJSON(fullfile(declarations, 'nodes.v0.json'));
host = readJSON(fullfile(declarations, 'hosts', 'octave.json'));
downstream = battery.downstream.regression;
results = {}; fixtures = containers.Map();
nodes = asCells(battery.nodes);
for i = 1:numel(nodes)
    items = asCells(nodes{i}.cases);
    for j = 1:numel(items)
        item = items{j};
        if isempty(regexp(item.id, selection, 'once')), continue; end
        if ~isKey(fixtures, item.fixture)
            fixtures(item.fixture) = readJSON(fullfile(declarations, 'fixtures', [item.fixture '.json']));
        end
        data = cohort(fixtures(item.fixture));
        prefix = fullfile(directory, sprintf('case%03d', numel(results) + 1));
        results{end+1} = runCase(nodes{i}, item, data, prefix, downstream); %#ok<AGROW>
        if j == 1, checkRefusals(nodes{i}, item, data); end
    end
end
predictInNewProcess(directory);
for i = 1:numel(results), results{i} = compareSaved(results{i}); end
if isKey(fixtures, 'regression'), negativeControls(nodes, fixtures, downstream); end
report(results, host);
end

% ------------------------------------------------------------- one case

function result = runCase(node, item, data, prefix, downstream)
result = struct('id', item.id, 'role', item.role, 'stage', '', 'message', '', 'difference', 0, ...
    'archive', '', 'prefix', prefix, 'expected', []);
refusedByMethods = strcmp(item.direct.outcome, 'refused');
try
    expected = directCase(node, item, data, downstream);
    if refusedByMethods, result = fail(result, 'direct', 'Methods accepted a declared refusal'); return; end
catch err
    if ~refusedByMethods || ~mentions(err.message, item.direct)
        result = fail(result, 'direct', err.message); return;
    end
end
[recordText, recipe, options] = pipelineCase(node, item, data, downstream);
try
    model = trained(recordText, recipe, options{:});
    if refusedByMethods, result = fail(result, 'pipeline', 'the pipeline accepted what Methods refuses'); return; end
catch err
    if ~refusedByMethods, result = fail(result, 'pipeline', err.message);
    elseif ~mentions(err.message, item.direct), result = fail(result, 'pipeline', err.message);
    else, result.stage = 'refused by Methods'; end
    return;
end
result.expected = expected.test;
got = outOfFold(model);
if ~isequal(sort(got.ids(:)), sort(expected.oofIds(:)))
    result = fail(result, 'pipeline', 'the out-of-fold sample IDs differ'); return;
end
result.difference = gap(joined(got, expected.oofIds), expected.oof);
if isfield(expected, 'folds') && ~isequal(got.folds, expected.folds)
    result = fail(result, 'pipeline', 'the folds differ from the direct folds'); return;
end
if result.difference > 0, result.stage = 'pipeline'; result.message = 'out-of-fold values differ'; end
xTest = data.x(data.test, :); idsTest = data.ids(data.test); %#ok<NASGU>
fitted = []; %#ok<NASGU>
if isempty(model.transformed)
    nirs4all.export(model, [prefix '.model.n4a']);
else   % unscored operation: its refit block carries the fitted state
    blocks = nirs4all.internal.parts(nirs4all.internal.member(nirs4all.native_json(model.rows), 'blocks'));
    fitted = nirs4all.internal.member(blocks{end}, 'fitted'); %#ok<NASGU>
end
save('-v7', [prefix '.mat'], 'xTest', 'idsTest', 'fitted');
% The archive takes no operands: its recipe and its record hold all fit inputs.
[recordText, recipe] = pipelineCase(node, item, data, downstream, true);
flags = struct('recipe', nirs4all.internal.toJSON(recipe, true), 'source_id', 'spectra', 'methods_library', getenv('N4M_LIBRARY_PATH'), ...
    'methods_library_sha256', getenv('N4M_EXPECTED_LIBRARY_SHA256'), 'run_id', 'run:battery', 'container_id', 'battery', 'archive', [prefix '.n4a']);
if isfield(data, 'survival'), flags.prediction_names = '["risk"]'; end
writeText([prefix '.recipe.json'], flags.recipe); flags.recipe = [prefix '.recipe.json'];
writeText([prefix '.test.json'], record(data, data.test, 'predict', false, false, false));
try, produced = nirs4all.command('n4a-produce', flags, recordText); writeText([prefix '.sha256'], produced.archive_sha256); catch err, result.archive = err.message; end
end

function model = trained(recordText, recipe, operands, varargin)
if nargin < 3, operands = []; end
model = nirs4all.run(recipe, nirs4all.dataset(recordText, [], 'operands', operands), 'save_artifacts', false, 'save_charts', false, varargin{:});
end

function yes = mentions(message, declared)
% The Methods status (written "invalid argument" or "InvalidArgument"), and its detail if any.
yes = ~isempty(strfind(strrep(lower(message), ' ', ''), strrep(lower(declared.status), '_', ''))) && ...
    (isempty(declared.detail) || ~isempty(strfind(message, declared.detail)));
end

function result = fail(result, stage, message)
result.stage = stage; result.message = message; result.difference = Inf;
end

function value = gap(a, b)
% Largest absolute difference; 0 means equal bits, Inf another shape or another non-finite value.
if isequal(a, b), value = 0;
elseif ~isequal(size(a), size(b)), value = Inf;
else, value = max(abs(a(:) - b(:))); if isnan(value), value = Inf; end
end
end

% -------------------------------------------- reference from direct calls

function out = directCase(node, item, data, downstream, change)
% Fold predictions and refit predictions of the test rows, by +n4m calls only.
% CHANGE is used by the negative controls: 'leak' or a parameter struct.
if nargin < 5, change = ''; end
params = directParameters(node, item);
if isstruct(change), params = overlay(params, change); end
train = data.train;
fold = data.fold(train); splits = cell(1, 4);
for k = 1:4, splits{k} = {train(fold ~= k - 1), train(fold == k - 1)}; end
refit = train;
if strcmp(item.role, 'splitter')
    y = []; if isfield(item.inputs, 'y'), y = data.y(train, :); end
    made = n4m.procedure(node.id, data.x(train, :), params, [], y, auxiliary(item, data, train));
    splits = cell(1, numel(made.folds)); out.folds = splits;
    for k = 1:numel(splits)
        % A fold is a set of samples; the fit reads them in dataset order.
        splits{k} = {sort(train(double(made.folds(k).train) + 1)), sort(train(double(made.folds(k).test) + 1))};
        out.folds{k} = {sort(data.ids(splits{k}{1})), sort(data.ids(splits{k}{2}))};
    end
    if numel(splits) == 1, refit = splits{1}{1}; end
end
sums = 0; counts = zeros(numel(data.ids), 1);
for k = 1:numel(splits)
    fit = splits{k}{1}; held = splits{k}{2};
    if strcmp(change, 'leak'), fit = train; end
    values = fitPredict(node, item, params, data, fit, held, downstream);
    if k == 1, sums = zeros(numel(data.ids), size(values, 2)); end
    sums(held, :) = sums(held, :) + values;
    counts(held) = counts(held) + 1;
end
held = train(counts(train) > 0); out.oofIds = data.ids(held);
out.oof = bsxfun(@rdivide, sums(held, :), counts(held));
out.test = fitPredict(node, item, params, data, refit, data.test, downstream);
end

function values = fitPredict(node, item, params, data, fit, query, downstream)
x = data.x(fit, :); y = data.y(fit, :); probe = data.x(query, :);
aux = auxiliary(item, data, fit);
step = {struct('method_id', node.id, 'params', params)};
switch item.role
    case 'classifier'
        model = n4m.RolePipeline(step); aux.labels = data.codes(fit);
        model.fit(x, [], aux);
        values = data.classes(double(model.predictLabels(probe)) + 1); return;
    case {'regressor', 'multi_source'}
        if ~any(strcmp('transform', asCells(item.compare)))
            model = n4m.RolePipeline(step); model.fit(x, y, aux); values = model.predict(probe); return;
        end
        [x, probe] = transformBoth(step, x, y, aux, probe);
    case 'transform'
        if ~isfield(item.inputs, 'y'), [x, probe] = transformBoth(step, x, [], aux, probe);
        else, [x, probe] = transformBoth(step, x, y, aux, probe); end
    case 'filter'
        model = n4m.RolePipeline(step); model.fit(x, y, aux);
        keep = logical(model.fitKeepMask()); x = x(keep, :); y = y(keep, :);
    case 'augmenter'
        if isfield(item.inputs, 'y')
            made = n4m.procedure(node.id, x, params, [], y, aux); y = [y; made.Y];
        else
            made = n4m.procedure(node.id, x, params, [], [], aux); y = [y; y];
        end
        x = [x; made.X];
end
last = n4m.RolePipeline({struct('method_id', downstream.method_id, 'params', downstream.parameters)});
last.fit(x, y); values = last.predict(probe);
end

function [x, probe] = transformBoth(step, x, y, aux, probe)
% A node that transforms and predicts is a model in last position, so the
% identity-free ridge after it only makes it a transform; its output is read.
step{2} = struct('method_id', 'models.regularized.ridge');
model = n4m.RolePipeline(step); target = y;
if isempty(y), target = (1:size(x, 1)).'; end
model.fit(x, target, aux); x = model.transform(x); probe = model.transform(probe);
end

function params = directParameters(node, item)
% Every declared default that is set and active, then the case values.
declared = asCells(node.parameters); given = item.parameters; params = struct();
for i = 1:numel(declared)
    p = declared{i};
    if isfield(given, p.name), params.(p.name) = double_(given.(p.name));
    elseif ~isUnset(p.default), params.(p.name) = double_(p.default); end
end
for i = 1:numel(declared)
    p = declared{i};
    if ~isfield(p, 'active_when') || isfield(given, p.name) || ~isfield(params, p.name), continue; end
    rule = p.active_when;
    if ~isfield(params, rule.parameter) || ~any(cellfun(@(v) isequal(v, params.(rule.parameter)), asCells(rule.values)))
        params = rmfield(params, p.name);
    end
end
end

function value = isUnset(value)
% null decodes to [] of size 0x0; so does the declared empty array default.
value = isnumeric(value) && isempty(value);
end

function value = double_(value)
if iscell(value) && all(cellfun(@isnumeric, value)), value = cell2mat(value); end
end

function aux = auxiliary(item, data, rows)
aux = struct(); names = fieldnames(item.inputs);
for i = 1:numel(names)
    switch names{i}
        case 'axis', aux.axis = data.axis;
        case 'groups', aux.groups = data.groupCodes(rows);
        case 'sample_weight', aux.sample_weight = data.weight(rows);
        case 'target_domain', aux.X_target = data.xTarget(rows, :);
        case 'blocks', aux.block_sizes = data.blocks;
        case 'feature_groups', aux.feature_groups = data.featureGroups;
    end
end
end

function checkRefusals(node, item, data)
% Methods names a missing required input or parameter when it is called directly.
declared = asCells(node.refusals); all = data.train;
for i = 1:numel(declared)
    r = declared{i}; params = directParameters(node, item); y = data.y(all, :); aux = auxiliary(item, data, all);
    if ~isfield(item.inputs, 'y'), y = []; end
    if strcmp(item.role, 'classifier'), aux.labels = data.codes(all); end
    if isfield(r, 'without_parameter'), params = rmfield(params, r.without_parameter);
    elseif strcmp(r.without_input, 'y'), y = [];
    else
        name = r.without_input;
        if strcmp(name, 'blocks'), name = 'block_sizes'; elseif strcmp(name, 'target_domain'), name = 'X_target'; end
        aux = rmfield(aux, name);
    end
    message = '';
    try
        if any(strcmp(item.role, {'splitter', 'augmenter'}))
            n4m.procedure(node.id, data.x(all, :), params, [], y, aux);
        else
            model = n4m.RolePipeline({struct('method_id', node.id, 'params', params)}); model.fit(data.x(all, :), y, aux);
        end
    catch err, message = err.message; end
    assert(mentions(message, r), '%s: expected "%s", got "%s"', item.id, r.detail, message);
end
end

% --------------------------------------------------- the SDK pipeline

function [text, recipe, options] = pipelineCase(node, item, data, downstream, archive)
% With ARCHIVE, the fit inputs are in the recipe or in the record, not in operands.
if nargin < 5, archive = false; end
roles = asCells(node.roles); operands = struct();
switch item.role
    case 'transform', role = 'transformer'; if any(strcmp('selector', roles)), role = 'selector'; end
    case 'filter', role = 'sample_filter';
    case 'multi_source', role = 'regressor'; if any(strcmp('transform', asCells(item.compare))), role = 'transformer'; end
    otherwise, role = item.role;
end
step = struct('method_id', node.id, 'role', role, 'params', pipelineParameters(node, item));
if any(strcmp('retains_training_rows', asCells(node.capabilities))), step.allow_training_rows_in_artifact = true; end
if strcmp(role, 'augmenter')
    step.augmentation_policy = struct('sample_scope', 'train_only', 'feature_scope', 'none');
end
bound = struct(); keys = data.feature_names; names = fieldnames(item.inputs);
for i = 1:numel(names)
    switch names{i}
        case 'axis', bound.axis = struct('source', true, 'unit', 'nm');
        case 'groups', bound.groups = struct('relations', true);
        case 'blocks', bound.blocks = data.blocks(:).';
        case 'sample_weight'
            bound.sample_weight = struct('metadata', 'weight');
            operands.metadata.weight = containers.Map(data.ids(data.train), data.weight(data.train));
            if archive, bound.sample_weight = struct('values', operands.metadata.weight); end
        case 'feature_groups'
            bound.feature_groups = struct('source', true);
            operands.feature_groups = containers.Map(keys, data.featureGroups);
            if archive, bound.feature_groups = struct('features', operands.feature_groups); end
        case 'target_domain'
            if archive, bound.target_source = 1; continue; end
            bound.target_domain = 'standards'; rows = containers.Map();
            for r = data.train(end:-1:1).', rows(data.ids{r}) = data.xTarget(r, :); end
            operands.domains.standards = struct('mode', 'paired', 'feature_ids', {keys}, 'rows', rows);
    end
end
if ~isempty(fieldnames(bound)), step.fit_inputs = bound; end
steps = {step};
if ~any(strcmp(role, {'regressor', 'classifier'}))
    steps{2} = struct('method_id', downstream.method_id, 'role', 'regressor', 'params', downstream.parameters);
end
recipe = struct('steps', {steps}, 'candidates', {{struct()}});
if isempty(fieldnames(operands)), operands = []; end
options = {operands}; if isfield(data, 'survival'), options = [options, {'prediction_names', {'risk'}}]; end
text = record(data, data.train, 'train', ~strcmp(item.role, 'splitter'), isfield(item.inputs, 'groups'), ...
    archive && isfield(item.inputs, 'target_domain'));
end

function params = pipelineParameters(node, item)
% One-element arrays stay arrays in JSON.
params = item.parameters; declared = asCells(node.parameters);
for i = 1:numel(declared)
    name = declared{i}.name;
    if isfield(params, name) && ~isempty(strfind(declared{i}.type, 'array'))
        params.(name) = num2cell(double_(params.(name)));
        params.(name) = reshape(params.(name), 1, []);
    end
end
end

function text = record(data, rows, partition, withFolds, withGroups, withReference)
n = numel(rows); ids = data.ids(rows); names = {'response'};
folds = repmat({NaN}, n, 1);
if withFolds, folds = arrayfun(@(k) sprintf('fold.%d', k), data.fold(rows), 'UniformOutput', false); end
y = struct('dtype', 'float64', 'shape', {{n}}, 'values', data.y(rows, :)); task = 'regression';
if size(data.y, 2) > 1
    names = arrayfun(@(k) sprintf('y%d', k), 0:size(data.y, 2) - 1, 'UniformOutput', false);
    y.shape = {n, size(data.y, 2)};
end
if isfield(data, 'survival'), names = {'time', 'event'}; end
if isfield(data, 'classes')
    task = 'classification'; y.dtype = 'int64'; y.values = data.classes(data.codes(rows) + 1);
end
if isnumeric(y.values) && size(y.values, 2) == 1, y.values = y.values(:).'; end
source = struct('name', 'spectra', 'sample_ids', {ids}, 'representation_id', 'signal_1d', ...
    'axes', {{'sample', 'wavelength'}}, 'feature_names', {data.feature_names}, ...
    'axis_units', struct('wavelength', 'nm'), 'axis_coordinates', struct('wavelength', data.axis(:).'), ...
    'array', struct('dtype', 'float64', 'shape', [n size(data.x, 2)], 'values', data.x(rows, :)));
sources = {source};
if withReference   % the reference instrument, with its rows in reverse order
    order = n:-1:1; source.name = 'reference'; source.sample_ids = ids(order);
    source.array.values = data.xTarget(rows(order), :); sources{2} = source;
end
groups = NaN;
if withGroups, groups = struct('dtype', 'int64', 'shape', {{n}}, 'values', data.groups(rows)); end
dataset = struct('schema', 'nirs4all.multimodal-dataset', 'schema_version', 1, 'name', 'battery', ...
    'task_type', task, 'sample_ids', {ids}, 'sources', {sources}, 'target_names', {names}, 'y', y, ...
    'groups', groups, 'partitions', struct('dtype', '<U7', 'shape', {{n}}, 'values', {repmat({partition}, n, 1)}));
text = nirs4all.internal.toJSON(struct('schema', 'nirs4all.dataset.v1', 'schema_version', 1, ...
    'origin_ids', {ids}, 'fold_ids', {folds}, 'dataset', dataset), true);
end

function out = outOfFold(model)
if ~isempty(model.transformed)
    blocks = asCells(model.transformed); out.ids = {}; out.values = [];
    for i = 1:numel(blocks) - 1
        out.ids = [out.ids; blocks{i}.sample_ids(:)]; out.values = [out.values; blocks{i}.values];
    end
    return;
end
found = model.best.predictions('partition', {'cv', 'validation'}, 'predictor', 'average'); out.ids = found.sample_ids(:); out.values = numbered(found.predicted);
rows = model.fold_samples; folds = unique(rows.fold, 'stable').'; of_role = @(fold, role) sort(rows.sample_ids(strcmp(rows.fold, fold) & strcmp(rows.role, role)));
out.folds = cellfun(@(fold) {of_role(fold, 'learned'), of_role(fold, 'predicted')}, folds, 'UniformOutput', false);
end

function values = numbered(values)
% A model of classes gives their names, and the battery their numbers.
if iscell(values), values = str2double(values); end
end

function values = joined(got, ids)
[~, at] = ismember(ids, got.ids); values = got.values(at, :);
end

% -------------------------------------------------- saved models

function predictInNewProcess(directory)
here = fileparts(mfilename('fullpath')); quoted = @(p) ['''' strrep(p, '''', '''''') ''''];
code = sprintf('addpath(%s,%s); node_battery_replay(%s);', quoted(fileparts(here)), quoted(here), quoted(directory));
if exist('OCTAVE_VERSION', 'builtin') ~= 0, program = fullfile(OCTAVE_HOME(), 'bin', 'octave-cli'); option = '-qf --eval';
else, program = fullfile(matlabroot(), 'bin', 'matlab'); option = '-batch'; end
[status, detail] = system(sprintf('"%s" %s "%s"', program, option, code));
assert(status == 0, 'The new process failed: %s', detail);
end

function result = compareSaved(result)
file = [result.prefix '.replayed.mat'];
if isempty(result.expected) || exist(file, 'file') ~= 2, return; end
saved = load(file);
for kind = {'record', 'archive'}
    if ~isfield(saved, kind{1}), continue; end
    [value, message] = compareOne(saved.(kind{1}).values, saved.(kind{1}).message, result.expected);
    if value > 0 && isempty(result.stage), result.stage = 'replay'; result.message = [kind{1} ': ' message]; end
    result.difference = max(result.difference, value);
end
end

function [value, message] = compareOne(got, failure, expected)
value = gap(got, expected); message = failure;
if value > 0 && isempty(message), message = 'the replayed predictions differ'; end
if ~isempty(failure), value = Inf; end
end

% ---------------------------------------------------- controls and report

function negativeControls(nodes, fixtures, downstream)
% The exact comparison must see a leak, shuffled rows, another parameter and another state.
ids = cellfun(@(n) n.id, nodes, 'UniformOutput', false);
data = cohort(fixtures('regression'));
node = nodes{strcmp(ids, 'models.pls.pls_regression')}; items = asCells(node.cases); item = items{1};
good = directCase(node, item, data, downstream);
[text, recipe] = pipelineCase(node, item, data, downstream);
model = trained(text, recipe); got = outOfFold(model); values = joined(got, good.oofIds);
assert(gap(values, good.oof) == 0);
leak = directCase(node, item, data, downstream, 'leak');
assert(gap(values, leak.oof) > 1e-6, 'a fit on held-out rows must be visible');
assert(gap(values([2:end 1], :), good.oof) > 1e-6, 'shuffled identities must be visible');
other = directCase(node, item, data, downstream, struct('n_components', 1));
assert(gap(values, other.oof) > 1e-6, 'another parameter must be visible');
replayed = nirs4all.predict(model, data.x(data.test, :)); replayed = replayed.predicted;
assert(gap(replayed, good.test) == 0 && gap(replayed, other.test) > 1e-6, 'another fitted state must be visible');
fprintf('Negative controls: leak, shuffled rows, parameter and fitted state are all detected.\n');
end

function report(results, host)
declared = host.refusals; tolerances = host.tolerances; problems = {};
counts = struct('exact', 0, 'within_tolerance', 0, 'refused_by_methods', 0, 'declared_scope', 0, 'declared_defect', 0, 'n4a', 0);
for i = 1:numel(results)
    r = results{i}; entry = []; rule = [];
    if isfield(declared, r.id), entry = declared.(r.id); end
    if isfield(tolerances, r.id), rule = tolerances.(r.id);
    elseif isfield(tolerances, ['role:' r.role]), rule = tolerances.(['role:' r.role]); end
    if ~isempty(entry)
        if strcmp(r.stage, entry.stage) && ~isempty(strfind(r.message, entry.message))
            counts.(['declared_' entry.kind]) = counts.(['declared_' entry.kind]) + 1;
        else
            problems{end+1} = sprintf('%s: declared refusal not observed (stage "%s", %s)', r.id, r.stage, r.message); %#ok<AGROW>
        end
        continue;
    end
    if strcmp(r.stage, 'refused by Methods'), counts.refused_by_methods = counts.refused_by_methods + 1; continue; end
    if isempty(r.stage), counts.exact = counts.exact + 1;
    elseif ~isempty(rule) && r.difference <= rule.atol, counts.within_tolerance = counts.within_tolerance + 1;
    else, problems{end+1} = sprintf('%s: %s: %s (difference %.3g)', r.id, r.stage, r.message, r.difference); continue; end %#ok<AGROW>
    if isempty(r.archive), counts.n4a = counts.n4a + 1;
    else, fprintf('no .n4a for %s: %s\n', r.id, r.archive); end
end
disp(counts);
assert(isempty(problems), '%d of %d cases failed:\n%s', numel(problems), numel(results), strjoin(problems, sprintf('\n')));
fprintf('node_battery: %d cases, none unexplained.\n', numel(results));
end

% --------------------------------------------------------------- data

function data = cohort(f)
data = struct('ids', {f.sample_ids}, 'x', f.x, 'axis', f.axis.values(:), 'y', zeros(numel(f.sample_ids), 1));
isTrain = strcmp(f.partition, 'train'); data.train = find(isTrain); data.test = find(~isTrain);
data.fold = f.fold(:);
data.feature_names = arrayfun(@(k) sprintf('f%d', k), 0:size(f.x, 2) - 1, 'UniformOutput', false);
if isfield(f, 'y'), data.y = f.y; end
if isfield(f, 'labels')
    % The matrix route takes int64 classes: text labels are numbered in sorted order.
    [data.classes, ~, codes] = unique(f.labels); data.codes = codes(:) - 1;
    if ~isnumeric(data.classes), data.classes = (0:numel(data.classes) - 1).'; end
end
if isfield(f, 'groups'), data.groups = f.groups; [~, ~, codes] = unique(f.groups); data.groupCodes = codes(:) - 1; end
if isfield(f, 'sample_weight'), data.weight = f.sample_weight(:); end
if isfield(f, 'x_target'), data.xTarget = f.x_target; end
if isfield(f, 'y_columns'), data.survival = true; end
if isfield(f, 'blocks')
    data.blocks = f.blocks(:); data.featureGroups = [];
    for k = 1:numel(data.blocks), data.featureGroups = [data.featureGroups; (k - 1) * ones(data.blocks(k), 1)]; end
end
end

function value = readJSON(path)
value = nirs4all.internal.fromJSON(fileread(path), 'makeValidName', false);
end

function value = asCells(value)
if ischar(value), value = {value};
elseif isstruct(value) || isnumeric(value) || islogical(value), value = num2cell(value); end
value = reshape(value, 1, []);
end

function value = overlay(value, change)
names = fieldnames(change);
for i = 1:numel(names), value.(names{i}) = change.(names{i}); end
end

function writeText(path, text)
file = fopen(path, 'w'); fwrite(file, unicode2native(text, 'UTF-8'), 'uint8'); fclose(file);
end
