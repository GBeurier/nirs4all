% The matrices, and what the user says of their columns.
function [described, matrices] = datasetSources(X)
if isa(X, 'containers.Map'), names = X.keys(); sources = X.values();
elseif isstruct(X) && isscalar(X), names = fieldnames(X).'; sources = struct2cell(X).';
else, names = {''}; sources = {X}; end
if isstruct(X) && all(cellfun(@iscolumn, sources))
    matrices = {nirs4all.internal.matrix(cell2mat(sources), 'X')};
    described = {struct('columns', {names})};
    return
end
matrices = cell(size(names)); described = cell(size(names));
for i = 1:numel(names)
    source = struct(); block = sources{i};
    if ~isempty(names{i}), source.name = names{i}; end
    if isa(block, 'table')
        source.columns = block.Properties.VariableNames;
        for key = source.columns
            if ~isnumeric(block.(key{1})), error('nirs4all:Argument', 'X needs numbers in column %s', key{1}); end
        end
        block = block{:,:};
    end
    matrices{i} = nirs4all.internal.matrix(block, 'X');
    described{i} = source;
end
end
