function made = retrain(source, data, varargin)
%RETRAIN Train a model again on new data with targets.
%   SOURCE is the result of nirs4all.run, a session, or the path of a .n4a file. The option mode is 'full', which
%   trains the whole recipe with its folds, or 'transfer', which keeps the fitted steps before the model and
%   fits the last model once on all the rows, without scores. For a transfer, newModel is another model, as a step.
%   randomState is the seed of a full training, in place of the one of the recipe.
o = nirs4all.internal.options(struct('mode', 'full', 'newModel', [], 'randomState', []), varargin); model = nirs4all.internal.asModel(source); full = strcmp(o.mode, 'full');
if strcmp(model.kind, 'multimodal')
    if ~full, error('nirs4all:Argument', 'A multimodal model has no transfer'); end
    if ~isempty(o.randomState), error('nirs4all:Argument', 'A multimodal model takes no randomState'); end
    made = nirs4all.internal.Model('multimodal', nirs4all.internal.call('native-multimodal-retrain', nirs4all.internal.ask('retrain'), nirs4all.internal.object( ...
        'model', model.native_json, 'dataset', nirs4all.internal.datasetText(data))));
elseif full && isempty(o.newModel) && strcmp(model.kind, 'run')
    data = nirs4all.internal.asDataset(data);
    made = nirs4all.internal.Model('run', nirs4all.internal.call('pipeline-retrain', nirs4all.internal.ask('retrain'), nirs4all.internal.object( ...
        'model', model.native_json, 'dataset', data.record, 'operands', data.beside.operands, ...
        'random_state', nirs4all.internal.optional(o.randomState))));
else
    [destination, cleanup] = nirs4all.internal.temporary(); flags = nirs4all.internal.ask('retrain'); flags.destination = destination; %#ok<ASGLU>
    if strcmp(model.kind, 'fit'), [flags.archive, given] = nirs4all.internal.temporary(model.archive); end %#ok<ASGLU>
    nirs4all.internal.warn(nirs4all.internal.call('model-retrain', flags, nirs4all.internal.object('mode', jsonencode(o.mode), 'model', model.native_json, ...
        'dataset', nirs4all.internal.datasetText(data), 'new_model', nirs4all.internal.optional(o.newModel, @nirs4all.internal.recipeText), ...
        'random_state', nirs4all.internal.optional(o.randomState))));
    made = nirs4all.internal.Model('fit', destination);
end
if isa(source, 'nirs4all.internal.Session'), source.model = made; end
end
