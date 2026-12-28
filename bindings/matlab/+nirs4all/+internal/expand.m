function answer = expand(recipe, whole, given)
%EXPAND Ask Core for the variants of a recipe.
defaults = struct('random_state', [], 'sample', [], 'start', 0, 'stop', []);
if whole, defaults.changes = false; end
o = nirs4all.internal.options(defaults, given); all = {'false', 'true'};
answer = nirs4all.internal.warn(nirs4all.internal.call('expand_recipe', struct(), nirs4all.internal.object('template', nirs4all.internal.recipeText(recipe), 'recipe', all{whole + 1}, ...
    'random_state', nirs4all.internal.optional(o.random_state), 'sample', nirs4all.internal.optional(o.sample), 'start', nirs4all.internal.toJSON(o.start), 'stop', nirs4all.internal.optional(o.stop), 'changes', all{(whole && o.changes) + 1})));
end
