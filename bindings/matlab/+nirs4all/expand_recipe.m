function page = expand_recipe(recipe, varargin)
%EXPAND_RECIPE A page of the variants of a recipe, with the choices that made each of them.
%   Options: random_state, sample, and start and stop, the places of the page from 0, and
%   changes: true adds in words the steps of the first variant, and what each other one changes.
page = nirs4all.internal.expand(recipe, true, varargin);
end
