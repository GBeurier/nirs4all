function answer = onDataset(command, model, data, partition, pairs, destination)
%ONDATASET Ask Core about the model of a run, or about its .n4a file, on a dataset with targets.
stored = nirs4all.internal.isPath(model); known = '';
if ~isempty(destination) && ~stored
    error('nirs4all:Argument', 'Write the model to a .n4a file with nirs4all.export, and give this file as the model');
end
flags = nirs4all.internal.ask('audit'); flags.destination = nirs4all.internal.fullPath(destination);
if isa(model, 'function_handle')
    answer = onFunction(model, nirs4all.internal.datasetText(data), partition, pairs);
    return
elseif stored
    flags.archive = nirs4all.internal.fullPath(model);
else
    model = nirs4all.internal.asModel(model); known = model.native_json;
    if strcmp(model.kind, 'fit')
        [flags.archive, cleanup] = nirs4all.internal.temporary(model.archive); %#ok<ASGLU>
    elseif ~strcmp(model.kind, 'run')
        error('nirs4all:Argument', 'This needs the model of a run');
    end
end
answer = nirs4all.internal.warn(nirs4all.internal.call(command, flags, nirs4all.internal.object('model', known, 'dataset', nirs4all.internal.datasetText(data), ...
    'partition', nirs4all.internal.optional(partition, @jsonencode), pairs{:})));
end

% Keep the function in the caller. Core supplies the selected rows of each prediction.
function answer = onFunction(model, data, partition, pairs)
o = struct(pairs{:}); make = @nirs4all.internal.object; member = @nirs4all.internal.member;
records = {data}; parts = {partition}; sources = ''; matched = false;
if ~isfield(o, 'options')
    if ~isempty(o.training) || ~isempty(o.operands) || strcmp(o.mode, '"structural_refit"')
        error('nirs4all:Argument', 'structural_refit needs a model of a run');
    end
    sources = o.sources; matched = strcmp(o.mode, '"matched_recalibration"');
    if ~isempty(o.calibration)
        records{2} = member(o.calibration, 'dataset'); chosen = member(o.calibration, 'partition');
        if isempty(chosen), parts{2} = ''; else, parts{2} = jsondecode(chosen); end
    end
end
flags = struct('methods_library', nirs4all.internal.library());
reference = one('');
if isfield(o, 'options')
    answer = nirs4all.internal.call('conformal-pipeline', nirs4all.internal.ask('audit'), make('dataset', data, 'points', reference, pairs{:}));
else
    cases = cellfun(@one, nirs4all.internal.parts(o.scenarios), 'UniformOutput', false);
    answer = nirs4all.internal.call('robustness-predictions', flags, make('dataset', data, 'mode', o.mode, 'slice_by', o.slice_by, ...
        'training_ids', o.training_ids, 'calibration', o.calibration, 'calibrated', o.calibrated, 'reference', reference, 'scenarios', ['[' strjoin(cases, ',') ']']));
end
answer = nirs4all.internal.warn(answer);

    function text = one(scenario)
        count = 1 + (numel(records) == 2 && (isempty(scenario) || matched));
        given = make('datasets', ['[' strjoin(records(1:count), ',') ']'], 'partitions', nirs4all.internal.list(parts(1:count)), ...
            'scenario', scenario, 'sources', sources);
        result = nirs4all.internal.call('robustness-datasets', flags, given);
        rows = nirs4all.internal.cells(result.datasets);
        text = points(model, rows{1});
        if isfield(o, 'options'), return; end
        held = ''; if count == 2, held = points(model, rows{2}); end
        text = make('scenario', scenario, 'points', text, 'calibration', held);
    end
end

function text = points(model, rows)
info = struct('sampleIds', {rows.sample_ids}, 'numberedRows', rows.numbered_rows, 'groups', {rows.groups}, 'metadata', rows.metadata);
if nargin(model) == 1, values = model(rows.x); else, values = model(rows.x, info); end
classes = '';
if isstruct(values), classes = nirs4all.internal.list(values.classes); values = values.values; end
if isrow(values) && numel(rows.sample_ids) > 1, values = values(:); end
text = nirs4all.internal.object('sample_ids', nirs4all.internal.list(rows.sample_ids), 'values', nirs4all.internal.matrixJSON(values), 'classes', classes);
end
