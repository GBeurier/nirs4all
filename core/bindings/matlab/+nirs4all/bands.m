function value = bands(data, unit, src)
%BANDS Band positions in nm, cm-1 or the given unit. Sources start at one.
if nargin > 1, options.unit = unit; else, options = struct(); end
if nargin > 2, options.src = src - 1; end
value = nirs4all.internal.datasetAsk(data, 'bands', options);
end
