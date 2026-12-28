function values = generate_variants(recipe, varargin)
%GENERATE_VARIANTS The recipes that the generators of a recipe give (_or_, _range_...), in a cell array.
%   RECIPE is as in nirs4all.run. Options: random_state, sample (how many to draw), start and stop (from 0, stop excluded).
answer = nirs4all.internal.expand(recipe, false, varargin);
values = cellfun(@(variant) variant.value, nirs4all.internal.cells(answer.variants), 'UniformOutput', false);
end
