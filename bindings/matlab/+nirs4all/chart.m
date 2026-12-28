function drawn = chart(name, varargin)
%CHART A chart of a result or of a dataset, drawn by Core.
%   NAME is the name of a chart, as 'top_models', or a description that this function returned.
%   Options: result (a result of nirs4all.run or an experiment), dataset, file (a .svg or .png file; without it
%   DRAWN is the description), renderer (a host name or a named function handle) and the options of the chart.
%   For 'folds', give a dataset, pipeline and optional random_state to read the fold assignments before training.
%   Join scans with by_repetition (true or a metadata column name), repetition_method and
%   repetition_exclude_outliers as in nirs4all.results. In a heatmap, aggregate combines scores in each cell.
if mod(numel(varargin), 2), error('nirs4all:Argument', 'Give the options in pairs: a name and a value'); end
o = struct('result', [], 'dataset', [], 'file', ''); rest = struct();
for i = 1:2:numel(varargin)
    if isfield(o, varargin{i}), o.(varargin{i}) = varargin{i + 1}; else, rest.(varargin{i}) = varargin{i + 1}; end
end
if ischar(name)
    if nirs4all.internal.isPath(o.dataset), data = jsonencode(o.dataset);
    elseif isempty(o.dataset), data = '';
    else
        pairs = nirs4all.internal.members(o.dataset);
        data = nirs4all.internal.object(pairs{:});
    end
    shown = ''; if ~isempty(o.result), if ~isstruct(o.result), o.result = nirs4all.internal.asModel(o.result); end, shown = nirs4all.native_json(o.result); end
    if isfield(rest, 'pipeline'), rest.pipeline = nirs4all.internal.recipeText(rest.pipeline); end
    request = nirs4all.internal.object('chart', jsonencode(name), 'options', nirs4all.internal.recipeText(rest), 'result', shown, 'dataset', data);
else
    request = nirs4all.internal.untouched(name);
    if isfield(rest, 'renderer')
        [texts, names] = nirs4all.internal.parts(request);
        keep = ~strcmp(names, 'renderer'); pairs = [names(keep); texts(keep)];
        renderer = nirs4all.internal.member(nirs4all.internal.recipeText(rest), 'renderer');
        request = nirs4all.internal.object(pairs{:}, 'renderer', renderer);
    end
end
flags = struct('methods_library', nirs4all.internal.library());
if isempty(o.file), drawn = nirs4all.internal.call('chart', flags, request); return; end
[~, ~, suffix] = fileparts(o.file); flags.format = lower(suffix(2:end));
drawn = nirs4all.internal.call('chart', flags, request, nirs4all.internal.fullPath(o.file));
end
