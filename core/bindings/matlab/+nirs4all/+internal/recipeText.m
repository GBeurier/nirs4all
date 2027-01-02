function text = recipeText(recipe, run)
%RECIPETEXT JSON text of a recipe: text, the path of a JSON or YAML file, or a value.
if isstring(recipe) && isscalar(recipe), recipe = char(recipe); end
if ~ischar(recipe), text = nirs4all.internal.toJSON(steps(recipe)); return; end
if ~nirs4all.internal.isPath(recipe), text = recipe; return; end
if nargin > 1 && run, text = jsonencode(recipe); return; end
if exist(recipe, 'file') ~= 2, error('nirs4all:Argument', 'There is no recipe file %s', recipe); end
if strcmpi(recipe(max(1, end-4):end), '.json'), text = fileread(recipe); return; end
[~, text] = nirs4all.internal.call('recipe-read', struct('input', nirs4all.internal.fullPath(recipe)));
end

% A struct array is a list, a step with method_id gets its class, and the parameters of a step are an object.
function value = steps(value)
if iscell(value), value = cellfun(@steps, value, 'UniformOutput', false); return; end
if isa(value, 'function_handle')
    name = func2str(value);
    if exist(name, 'file') ~= 2, error('nirs4all:Argument', 'Use a named function on the path, as octave:my_model'); end
    value = nirs4all.operator(name);
end
if ~isstruct(value), return; end
if ~isscalar(value), value = arrayfun(@steps, value(:).', 'UniformOutput', false); return; end
if isfield(value, 'method_id') && ~any(isfield(value, {'role', 'bases'}))
    value.class = ['n4m:' value.method_id]; value = rmfield(value, 'method_id');
end
for name = fieldnames(value).'
    part = value.(name{1}); if strcmp(name{1}, 'finetune_params'), part = nirs4all.internal.withMetric(part); end
    if strcmp(name{1}, 'params') && isempty(part), part = struct(); end
    if any(strcmp(name{1}, {'pipeline', 'steps', 'candidates', 'bases'})) && isstruct(part), part = num2cell(part(:).'); end
    value.(name{1}) = steps(part);
end
end
