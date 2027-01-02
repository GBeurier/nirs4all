function [made, others] = columnsOf(pairs)
%COLUMNSOF The columns of a frame for PAIRS, a name and the cells of a user. OTHERS has as JSON the lists with cells of
%   several kinds.
made = {}; others = {};
for i = 1:2:numel(pairs)
    one = nirs4all.internal.column(pairs{i}, pairs{i + 1});
    if ischar(one), others = [others {pairs{i}, one}]; else, made = [made {pairs{i}, one}]; end %#ok<AGROW>
end
end
