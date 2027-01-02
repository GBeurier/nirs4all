function made = retrain(source, data, varargin)
%RETRAIN Train a model again on new data with targets.
%   SOURCE is the result of nirs4all.run, one of its models, a session, or the path of a .n4a file. The option mode is 'full', which
%   trains the whole recipe with its folds, repetition and aggregate settings, or 'transfer', which keeps the fitted steps before the model and
%   fits the last model once on all the rows, without scores. For a transfer, new_model is another model, as a step.
%   random_state is the seed of a full training, in place of the one of the recipe.
%   A full training gives Results, and a transfer a Model.
o = nirs4all.internal.options(struct('mode', 'full', 'new_model', [], 'random_state', []), varargin); members = nirs4all.internal.members(data);
request = nirs4all.internal.object('mode', jsonencode(o.mode), members{:}, 'new_model', nirs4all.internal.optional(o.new_model, @nirs4all.internal.recipeText), ...
    'random_state', nirs4all.internal.optional(o.random_state));
[flags, given] = nirs4all.internal.modelFlags(source, 'retrain'); kept = nirs4all.internal.Folder(); flags.destination = kept.at('results'); %#ok<ASGLU>
answer = nirs4all.internal.call('retrain', flags, request);
if isfield(answer, 'results'), made = nirs4all.internal.Results({answer.results}, {kept}); else, made = nirs4all.internal.openModel(answer.model, {kept}); end
if isa(source, 'nirs4all.internal.Session'), source.model = made; end
end
