function answer = expand(recipe, whole, given)
%EXPAND Ask Core for the variants of a recipe.
o = nirs4all.internal.options(struct('seed', [], 'sample', [], 'start', 0, 'stop', [], 'changes', []), given); all = {'false', 'true'};
answer = nirs4all.internal.warn(nirs4all.internal.call('expand_recipe', struct(), nirs4all.internal.object('template', nirs4all.internal.recipeText(recipe), 'recipe', all{whole + 1}, ...
    'seed', nirs4all.internal.optional(o.seed), 'sample', nirs4all.internal.optional(o.sample), 'start', nirs4all.internal.toJSON(o.start), 'stop', nirs4all.internal.optional(o.stop), 'changes', nirs4all.internal.optional(o.changes))));
end
