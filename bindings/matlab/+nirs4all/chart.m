function drawn = chart(name, varargin)
%CHART A chart of a result or of a dataset, drawn by Core.
%   NAME is the name of a chart, as 'top_k', or a description that this function returned.
%   Options: result (a result of nirs4all.run or an experiment), dataset, file (a .svg or .png file; without it
%   DRAWN is the description) and the options of the chart.
if mod(numel(varargin), 2), error('nirs4all:Argument', 'Give the options in pairs: a name and a value'); end
o = struct('result', [], 'dataset', [], 'file', ''); rest = struct();
for i = 1:2:numel(varargin)
    if isfield(o, varargin{i}), o.(varargin{i}) = varargin{i + 1}; else, rest.(varargin{i}) = varargin{i + 1}; end
end
if ischar(name)
    if ~isempty(o.dataset) && nirs4all.internal.isPath(o.dataset) && exist(o.dataset, 'file') ~= 2, rest.dataset = o.dataset; o.dataset = []; end
    shown = ''; if ~isempty(o.result), if ~isstruct(o.result), o.result = nirs4all.internal.asModel(o.result); end, shown = nirs4all.nativeJSON(o.result); end
    request = nirs4all.internal.object('chart', jsonencode(name), 'options', nirs4all.internal.toJSON(nirs4all.internal.snake(rest)), 'result', shown, 'dataset', nirs4all.internal.optional(o.dataset, @nirs4all.internal.datasetText));
else
    request = nirs4all.internal.untouched(name);
end
flags = struct('methods_library', nirs4all.internal.library());
if isempty(o.file), drawn = nirs4all.internal.call('chart', flags, request); return; end
[~, ~, suffix] = fileparts(o.file); flags.format = lower(suffix(2:end));
drawn = nirs4all.internal.call('chart', flags, request, nirs4all.internal.fullPath(o.file));
end
