function rows = predictionRows(rows)
%PREDICTIONROWS Decoded prediction rows as one struct array.
%   Rows can have optional fields (y_true_mask, score_links, independent_units).
%   They then decode to a cell array; a field that a row does not have is [].
if ~iscell(rows), return; end
names = {};
for k = 1:numel(rows), names = [names; setdiff(fieldnames(rows{k}), names)]; end %#ok<AGROW>
values = cell(numel(names), numel(rows));
for k = 1:numel(rows)
    for j = 1:numel(names)
        if isfield(rows{k}, names{j}), values{j, k} = rows{k}.(names{j}); end
    end
end
rows = cell2struct(values, names, 1);
end
