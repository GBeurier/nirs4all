function [result, nativeJson] = runPortablePipeline(source, dataset)
%RUNPORTABLEPIPELINE Delegate portable evaluation to the native Core owner.
%   RESULT = nirs4all.runPortablePipeline(SOURCE, DATASET) submits a recipe
%   (file, JSON or YAML text, struct, or loadPipelineDefinition value, with its
%   edits) to the owner, which admits the document without fitting, then
%   executes training or one KS or SPXY holdout. Results retain owner order and
%   score scope.
%
%   DATASET is a dense struct (X with one row per sample, y, and optionally
%   sample_ids, axis, metadata and provenance), an IO nirs4all.dataset.v1 record
%   as JSON text or nirs4all.dataset value, or dense dataset JSON text.
%
%   [RESULT, NATIVEJSON] = ... also returns the exact owner JSON. In the decoded
%   RESULT, null becomes empty or NaN, one-element arrays become scalars and
%   keys become valid field names. split.trainIndices and split.testIndices
%   are zero-based; identities holds the matching sample IDs.

if isstruct(source) && isscalar(source) && isfield(source, 'source') && ...
        isfield(source, 'original_root') && isfield(source, 'pipeline')
    original = definitionDocument(source);
    extension = '';
else
    [original, extension] = nirs4all.pipelineSource(source);
end
flags = struct();
request = '{"schema_version":1';
if ischar(original)
    if strcmp(extension, '.json')
        % Check that the text is one document before embedding it verbatim.
        try
            jsondecode(original);
        catch err
            error('nirs4all:InvalidPipeline', '%s', err.message);
        end
        request = [request ',"definition":' original];
    else
        % The owner decodes JSON or YAML, including flow-style YAML that
        % starts with a brace. Use the same snapshot for both operations.
        flags.definition_yaml = [tempname() '.yaml'];
        bytes = unicode2native(original, 'UTF-8');
        file = fopen(flags.definition_yaml, 'wb');
        if file < 0, error('nirs4all:WorkflowIO', 'Cannot write pipeline YAML'); end
        cleanup = onCleanup(@() delete(flags.definition_yaml)); %#ok<NASGU>
        count = fwrite(file, bytes, 'uint8');
        if fclose(file) ~= 0 || count ~= numel(bytes)
            error('nirs4all:WorkflowIO', 'Incomplete pipeline YAML');
        end
    end
else
    request = [request ',"definition":' documentJSON(original)];
end
ownerCall('portable-pipeline-plan', [request '}'], flags, true);

library = getenv('N4M_LIBRARY_PATH');
if isempty(library), library = getenv('N4M_LIB_PATH'); end
if isempty(library), library = getenv('PLS4ALL_LIB_PATH'); end
if isempty(library)
    error('nirs4all:MissingMethods', ...
        'Portable execution requires a Methods library; set N4M_LIBRARY_PATH.');
end
flags.methods_library = library;
[result, nativeJson] = ownerCall('portable-pipeline-run', ...
    [request ',"dataset":' datasetText(dataset) '}'], flags, false);
% Keep the established MATLAB cell-array presentation for ordered entries.
if isstruct(result.variants), result.variants = num2cell(result.variants); end
if isstruct(result.preprocessing), result.preprocessing = num2cell(result.preprocessing); end
if isempty(result.preprocessing), result.preprocessing = {}; end
end

function original = definitionDocument(definition)
% The untouched document, or the document with the edited visible fields.
baseline = nirs4all.loadPipelineDefinition(definition.source);
original = definition.source;
fields = {'name', 'description', 'random_state', 'pipeline'};
edited = fields(cellfun(@(name) isfield(definition, name) ~= isfield(baseline, name) || ...
    (isfield(definition, name) && ~isequaln(definition.(name), baseline.(name))), fields));
if isempty(edited), return; end
original = definition.original_root;
if ~isstruct(original) || ~isscalar(original) || ~any(isfield(original, {'pipeline', 'steps'}))
    original = struct();
end
for i = 1:numel(edited)
    name = edited{i}; key = name;
    if strcmp(name, 'pipeline') && ~isfield(original, 'pipeline') && isfield(original, 'steps'), key = 'steps'; end
    if isfield(definition, name), original.(key) = definition.(name);
    elseif isfield(original, key), original = rmfield(original, key); end
end
if ~any(isfield(original, {'pipeline', 'steps'})), original.pipeline = definition.pipeline; end
end

function text = datasetText(dataset)
% Dense arrays become explicit rows. The owner validates everything else.
if ~isstruct(dataset)
    if ischar(dataset) || isstring(dataset) || isa(dataset, 'nirs4all.PublicDataset')
        text = nirs4all.datasetJSON(dataset); return;
    end
elseif isscalar(dataset)
    if isfield(dataset, 'schema'), text = nirs4all.datasetJSON(dataset); return; end
    if all(isfield(dataset, {'X', 'y'}))
        text = denseText(dataset); return;
    end
    error('nirs4all:InvalidDataset', 'Dataset must contain X and y fields.');
end
error('nirs4all:InvalidDataset', ...
    'Portable execution requires a struct dataset, dataset JSON text or a nirs4all.dataset value.');
end

function text = denseText(dataset)
for key = {'X', 'y'}
    if isnumeric(dataset.(key{1})) && any(~isfinite(dataset.(key{1})(:)))
        error('nirs4all:InvalidDataset', 'dataset.%s must be finite', key{1});
    end
end
names = fieldnames(dataset); parts = cell(1, numel(names));
% A vector with both dimensions declared is the flat row-major form.
flat = any(isfield(dataset, {'rows', 'n_samples'})) && any(isfield(dataset, {'cols', 'n_features'}));
for i = 1:numel(names)
    value = dataset.(names{i});
    if strcmp(names{i}, 'X') && isnumeric(value) && isvector(value) && flat
        encoded = nirs4all.matrixJSON(value(:).'); encoded = encoded(2:end-1);
    elseif strcmp(names{i}, 'X') && isnumeric(value)
        encoded = nirs4all.matrixJSON(value);
    elseif strcmp(names{i}, 'y') && isnumeric(value) && isvector(value)
        encoded = nirs4all.matrixJSON(value(:).'); encoded = encoded(2:end-1);
    elseif strcmp(names{i}, 'sample_ids') && (iscellstr(value) || ischar(value) || isstring(value))
        encoded = nirs4all.sampleIdsJSON(value);
    else
        encoded = nirs4all.nativeJSON(value, true);
    end
    parts{i} = [jsonencode(names{i}) ':' encoded];
end
text = ['{' strjoin(parts, ',') '}'];
end

function text = documentJSON(original)
% MATLAB structs represent both maps and singleton arrays. Only the known
% document sequence shape is adapted; the owner interprets all recipe keys.
if isstruct(original) && isscalar(original)
    for key = {'pipeline', 'steps'}
        if isfield(original, key{1})
            original.(key{1}) = stepSequence(original.(key{1}));
        end
    end
else
    original = stepSequence(original);
end
text = nirs4all.nativeJSON(original, true);
end

function steps = stepSequence(steps)
if isstruct(steps), steps = num2cell(steps); end
if ~iscell(steps), return; end
% MATLAB uses [] and '' for an unset optional count. Preserve explicit
% values, including zero and false, for the owner's admission check.
for i = 1:numel(steps)
    step = steps{i};
    if ~isstruct(step) || ~isscalar(step) || ~isfield(step, 'class') || ...
            ~isfield(step, 'params') || ~isstruct(step.params) || ...
            ~isscalar(step.params) || ~isfield(step.params, 'n_train')
        continue
    end
    count = step.params.n_train;
    if isempty(count) && (isnumeric(count) || ischar(count)) && ...
            any(strcmp(step.class, {'n4m.KennardStone', 'splitters.kennard_stone', ...
            'n4m:splitters.kennard_stone', 'n4m.SPXY', 'splitters.spxy', 'n4m:splitters.spxy', ...
            'nirs4all.operators.splitters.KennardStoneSplitter', ...
            'nirs4all.operators.splitters.splitters.KennardStoneSplitter'}))
        steps{i}.params = rmfield(step.params, 'n_train');
    end
end
end

function [result, nativeJson] = ownerCall(operation, request, flags, admission)
try
    [result, nativeJson] = nirs4all.workflowCli('', operation, request, flags);
catch err
    if ~strcmp(err.identifier, 'nirs4all:NativeWorkflow'), rethrow(err); end
    detail = err.message;
    if admission && ~isempty(strfind(detail, '.params.n_train: unsupported portable KennardStone'))
        error('nirs4all:UnsupportedOperator', ...
            'Unsupported portable KennardStone parameter ''n_train'': training-count splits are not supported by this execution profile.');
    end
    if admission
        if ~isempty(strfind(detail, 'unsupported')) || ...
                ~isempty(strfind(detail, 'owner_route_required'))
            error('nirs4all:UnsupportedOperator', '%s', detail);
        end
        error('nirs4all:InvalidPipeline', '%s', detail);
    end
    if ~isempty(strfind(detail, '$.dataset'))
        error('nirs4all:InvalidDataset', '%s', detail);
    end
    rethrow(err);
end
end
