function drawn = chartOf(results, select, predictions, name, values)
%CHARTOF The description of a chart of results, or its file. VALUES are pairs: file, and the options of the chart.
if mod(numel(values), 2), values = [{'file'} values]; end
o = nirs4all.internal.pairs(values); path = ''; format = '';
if isfield(o, 'file'), path = o.file; o = rmfield(o, 'file'); [~, ~, suffix] = fileparts(path); format = jsonencode(lower(suffix(2:end))); end
answer = results.ask(select, nirs4all.internal.object('what', '"chart"', 'name', jsonencode(name), 'options', nirs4all.internal.recipeText(o), 'format', format), predictions);
if isempty(path), drawn = nirs4all.internal.fromJSON(answer.record); drawn.native_json = answer.record; return; end
drawn = nirs4all.internal.fullPath(path); nirs4all.internal.writeBytes(drawn, answer.files(1).bytes);
end
