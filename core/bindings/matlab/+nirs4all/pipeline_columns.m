function answer = pipeline_columns(recipe, data, varargin)
%PIPELINE_COLUMNS The number of columns that each step of a recipe receives and gives, without a fit.
%   DATA is a dataset, a number of columns, or the number of each source, as struct('nir', 200, 'raman', 900). In the
%   cells of ANSWER.steps, reads and gives have the form 'exact', 'at_most' or 'unknown', with the number columns.
%   ANSWER.refusal says why no pipeline of the recipe can be fitted. The option source_id names one source of the dataset.
o = nirs4all.internal.options(struct('source_id', ''), varargin); iscount = @(value) isnumeric(value) && isscalar(value);
flags = struct('methods_library', nirs4all.internal.library(), 'source_id', o.source_id);
if iscount(data) || isstruct(data) && isscalar(data) && all(structfun(iscount, data)), given = {'columns', nirs4all.internal.toJSON(data)};
else, [text, flags] = nirs4all.internal.sent(data, flags); given = {'dataset', text}; end
answer = nirs4all.internal.call('pipeline_columns', flags, nirs4all.internal.object(given{:}, 'pipeline', nirs4all.internal.recipeText(recipe)));
answer.steps = nirs4all.internal.cells(answer.steps);
end
