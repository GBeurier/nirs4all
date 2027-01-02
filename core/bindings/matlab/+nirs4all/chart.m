function drawn = chart(name, varargin)
%CHART A chart of a dataset or of an explanation, drawn by Core. Results, models and predictions have their own chart.
%   NAME is the name of a chart, as 'spectra', or a description that this function or a method chart returned.
%   Options: explanation (the answer of nirs4all.explain or of nirs4all.compare_preprocessings, and for 'exclusion_chart' the
%   result of the run on this dataset), dataset, file (a .svg or .png file; without it
%   DRAWN is the description), renderer (a host name or a named function handle) and the options of the chart.
%   For 'folds', give a dataset, pipeline and optional random_state to read the fold assignments before training.
%
%   Example:
%     nirs4all.chart('spectra', 'dataset', struct('X', X, 'y', y), 'file', 'spectra.svg');
if mod(numel(varargin), 2), error('nirs4all:Argument', 'Give the options in pairs: a name and a value'); end
o = struct('explanation', [], 'dataset', [], 'file', ''); rest = struct();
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
    shown = ''; folder = '';
    if isa(o.explanation, 'nirs4all.internal.Results'), places = o.explanation.places(); folder = jsonencode(places{1});
    elseif ~isempty(o.explanation), shown = nirs4all.internal.untouched(o.explanation); end
    if isfield(rest, 'pipeline'), rest.pipeline = nirs4all.internal.recipeText(rest.pipeline); end
    request = nirs4all.internal.object('chart', jsonencode(name), 'options', nirs4all.internal.recipeText(rest), 'result', shown, 'results', folder, 'dataset', data);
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
