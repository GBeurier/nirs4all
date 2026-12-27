function [text, stack] = recipe(recipe, o)
%RECIPE The text of a recipe with the options O of a run, for Core. STACK says that it has bases.
none = isempty(o.name) && isempty(o.randomState) && isequal(o.refit, true) && isempty(o.selection) && isempty(o.tuning);
text = ''; stack = false;
if ischar(recipe) || isstring(recipe), text = nirs4all.internal.recipeText(recipe); recipe = jsondecode(text); text = strtrim(text); end
if nirs4all.internal.isComplete(recipe)
    if ~none, error('nirs4all:Argument', 'This recipe names its schema, so it holds its own name, seed, refit, selection and tuning: write them in it'); end
    stack = isfield(recipe, 'bases'); if isempty(text), text = nirs4all.internal.recipeText(recipe); end
    return
end
root = {}; steps = text; listed = ~isempty(text) && text(1) == '[';
if ~listed && isstruct(recipe) && isscalar(recipe) && ~nirs4all.internal.isStep(recipe)
    inside = isfield(recipe, {'pipeline', 'steps'});
    if sum(inside) ~= 1, error('nirs4all:Argument', 'A recipe is a list of steps, or has this list under pipeline'); end
    if isempty(text), text = nirs4all.internal.recipeText(recipe); end
    [texts, names] = nirs4all.internal.parts(text);
    steps = texts{ismember(names, {'pipeline', 'steps'})};
    if isempty(o.randomState), o.randomState = field(recipe, 'random_state'); end
    if isempty(o.selection), o.selection = field(recipe, 'selection'); end
    rest = ~ismember(names, {'pipeline', 'steps', 'name', '_comment', 'random_state', 'selection'});
    root = [names(rest); texts(rest)];
elseif isempty(text)
    if isstruct(recipe), recipe = num2cell(recipe(:).'); end
    steps = nirs4all.internal.recipeText(recipe);
elseif ~listed && nirs4all.internal.isStep(recipe)
    steps = ['[' text ']'];
end
root = nirs4all.internal.object(root{:}, 'id', nirs4all.internal.optional(o.name, @jsonencode), 'root_seed', nirs4all.internal.optional(o.randomState), 'pipeline', steps);
refit = o.refit; if isempty(refit), refit = false; end
text = nirs4all.internal.object('schema', '"dag-ml.pipeline-dsl.v1"', 'dsl', root, 'refit', nirs4all.internal.toJSON(refit), ...
    'selection', nirs4all.internal.optional(o.selection), 'tuning', nirs4all.internal.optional(o.tuning));
end

function value = field(record, name)
value = []; if isfield(record, name), value = record.(name); end
end
