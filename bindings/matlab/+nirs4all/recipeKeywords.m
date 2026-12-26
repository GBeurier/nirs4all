function words = recipeKeywords(varargin)
%RECIPEKEYWORDS Words of the recipe language: a struct array with name, place, status and text.
p = inputParser(); addParameter(p, 'cli', ''); parse(p, varargin{:});
words = nirs4all.workflowCli(p.Results.cli, 'recipe-keywords', '', struct());
end
