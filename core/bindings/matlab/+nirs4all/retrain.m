function made = retrain(source, data, varargin)
%RETRAIN Train a model again on new data with targets.
%   SOURCE is the result of nirs4all.run, a session, or the path of a .n4a file. The option mode is 'full', which
%   trains the whole recipe with its folds, repetition and aggregate settings, or 'transfer', which keeps the fitted steps before the model and
%   fits the last model once on all the rows, without scores. For a transfer, new_model is another model, as a step.
%   random_state is the seed of a full training, in place of the one of the recipe.
o = nirs4all.internal.options(struct('mode', 'full', 'new_model', [], 'random_state', []), varargin); model = nirs4all.internal.asModel(source);
members = nirs4all.internal.members(data);
request = nirs4all.internal.object('mode', jsonencode(o.mode), 'model', model.native_json, ...
    members{:}, 'new_model', nirs4all.internal.optional(o.new_model, @nirs4all.internal.recipeText), ...
    'random_state', nirs4all.internal.optional(o.random_state));
[destination, cleanup] = nirs4all.internal.temporary(); flags = nirs4all.internal.ask('retrain'); flags.destination = destination; %#ok<ASGLU>
if ~isempty(model.archive), [flags.archive, given] = nirs4all.internal.temporary(model.archive); end %#ok<ASGLU>
made = nirs4all.internal.modelAnswer(nirs4all.internal.call('retrain', flags, request), destination);
if isa(source, 'nirs4all.internal.Session'), source.model = made; end
end
