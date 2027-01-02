function made = retrain(source, data, varargin)
%RETRAIN Train a model again on new data with targets.
%   SOURCE is the result of nirs4all.run, one of its models, a session, or the path of a .n4a file. Options:
%     mode          'full' trains the whole recipe again, with its variants, its search, and the folds, the repetition
%                   and the aggregate settings of the new data: another variant can win. 'model' trains the steps
%                   and the parameters of this model alone, on the same folds. 'transfer' keeps the fitted steps before
%                   the model and fits the last model once on all the rows, without scores
%     new_model     another model for a transfer, as a step
%     random_state  the seed, in place of the one of the recipe
%   A transfer gives a Model, and the others Results.
o = nirs4all.internal.options(struct('mode', 'full', 'new_model', [], 'random_state', []), varargin);
[flags, given] = nirs4all.internal.modelFlags(source, 'retrain'); [text, flags, operands] = nirs4all.internal.sent(data, flags);
request = nirs4all.internal.object('mode', jsonencode(o.mode), 'dataset', text, 'operands', operands, 'new_model', nirs4all.internal.optional(o.new_model, @nirs4all.internal.recipeText), ...
    'random_state', nirs4all.internal.optional(o.random_state));
kept = nirs4all.internal.Folder(); flags.destination = kept.at('results'); %#ok<ASGLU>
answer = nirs4all.internal.call('retrain', flags, request);
if isfield(answer, 'results'), made = nirs4all.internal.Results({answer.results}, {kept}); else, made = nirs4all.internal.openModel(answer.model, {kept}); end
if isa(source, 'nirs4all.internal.Session'), source.model = made; end
end
