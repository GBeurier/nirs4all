function answer = isComplete(recipe)
%ISCOMPLETE Whether a recipe names its schema, or has candidates or bases. Its text goes to Core as it is.
answer = isstruct(recipe) && isscalar(recipe) && any(isfield(recipe, {'schema', 'candidates', 'bases'}));
end
