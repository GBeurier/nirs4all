function [page, nativeJson] = expandRecipe(recipe, varargin)
%EXPANDRECIPE Recipes that the generators of a RECIPE stand for, without a run.
%   RECIPE is JSON text, or a cell array of steps. 'seed' fixes the random draws, 'sample'
%   draws this number of variants, 'start' and 'stop' are places from 0, the last one left out.
%   'changes', true adds in words the steps of the first variant ('first') and what each
%   variant changes from it.
%   PAGE has total_count and variants, a cell array of structs with 'value'. The value in
%   NATIVEJSON is exact: a list of one item is still a list there.
p = inputParser(); addParameter(p, 'seed', []); addParameter(p, 'sample', []);
addParameter(p, 'start', 0); addParameter(p, 'stop', []); addParameter(p, 'changes', false);
addParameter(p, 'cli', '');
parse(p, varargin{:}); options = p.Results; texts = cell(1, 5); names = {'seed', 'sample', 'start', 'stop', 'changes'};
for k = 1:5
    if ~isempty(options.(names{k})), texts{k} = nirs4all.nativeJSON(options.(names{k})); end
end
members = [names; texts];
record = nirs4all.requestJSON('template', nirs4all.nativeObjectJSON(recipe), 'recipe', 'true', members{:});
[page, nativeJson] = nirs4all.workflowCli(options.cli, 'recipe-expand', record, struct());
page.variants = nirs4all.asCells(page.variants);
nirs4all.showWarnings(page);
end
