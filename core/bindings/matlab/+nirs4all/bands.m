function value = bands(data, unit, src)
%BANDS Band positions in nm, cm-1 or the given unit. Sources start at one.
fields = {}; if nargin > 1, fields = {'unit', nirs4all.internal.optional(unit)}; end
if nargin > 2, fields = [fields {'src', nirs4all.internal.toJSON(src - 1)}]; end
data = nirs4all.internal.asDataset(data); [~, columns] = data.ask('bands', fields, {}); value = columns{1};
end
