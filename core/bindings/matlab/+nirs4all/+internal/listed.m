function made = listed(text, names)
%LISTED A table of the records in a JSON list. NAMES are its columns when the list is empty.
records = cellfun(@nirs4all.internal.decode, nirs4all.internal.parts(text), 'UniformOutput', false);
for i = 1:numel(records), names = [names setdiff(fieldnames(records{i}).', names, 'stable')]; end %#ok<AGROW>
columns = cellfun(@(name) column(records, name), names, 'UniformOutput', false);
made = nirs4all.internal.native(names, columns);
end

% Numbers, true or false, or a cell array of the other values.
function values = column(records, name)
values = cell(numel(records), 1);
for i = 1:numel(records), if isfield(records{i}, name), values{i} = records{i}.(name); end, end
single = cellfun(@(one) (isnumeric(one) || islogical(one)) && numel(one) < 2, values);
if ~all(single), return; end
if ~isempty(values) && all(cellfun(@islogical, values)), values = vertcat(values{:}); return; end
values(cellfun(@isempty, values)) = {NaN}; values = cellfun(@double, values);
end
