function answer = pipelineColumns(recipe, data, varargin)
%PIPELINECOLUMNS The number of columns that each step of a recipe receives and gives, without a fit.
%   DATA is a dataset, a number of columns, or the number of each source, as struct('nir', 200, 'raman', 900). In the
%   cells of ANSWER.steps, reads and gives have the form 'exact', 'at_most' or 'unknown', with the number columns.
%   ANSWER.refusal says why no pipeline of the recipe can be fitted. The option sourceId names one source of the dataset.
o = nirs4all.internal.options(struct('sourceId', ''), varargin); iscount = @(value) isnumeric(value) && isscalar(value);
if iscount(data) || isstruct(data) && isscalar(data) && all(structfun(iscount, data)), given = {'columns', nirs4all.internal.toJSON(data)};
else, given = nirs4all.internal.members(data); end
text = nirs4all.internal.recipe(recipe, struct('name', '', 'randomState', [], 'refit', true, 'selection', [], 'tuning', []));
flags = struct('methods_library', nirs4all.internal.library(), 'source_id', o.sourceId);
answer = nirs4all.internal.call('pipeline-columns', flags, nirs4all.internal.object(given{:}, 'pipeline', text));
answer.steps = nirs4all.internal.cells(answer.steps);
end
