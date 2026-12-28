function values = generate_variants(recipe, varargin)
%GENERATE_VARIANTS The recipes that the generators of a recipe give (_or_, _range_...), in a cell array.
%   RECIPE is as in nirs4all.run. Options: seed, and sample, the number of variants to draw.
answer = nirs4all.internal.expand(recipe, false, varargin);
values = cellfun(@(variant) variant.value, nirs4all.internal.cells(answer.variants), 'UniformOutput', false);
end
