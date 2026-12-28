% The matrices, and what the user says of their columns.
function [described, matrices] = datasetSources(X, o)
if isa(X, 'containers.Map'), names = X.keys(); sources = X.values();
elseif isstruct(X) && isscalar(X), names = fieldnames(X).'; sources = struct2cell(X).';
else, names = {''}; sources = {X}; end
if ~isempty(o.wavelengths) && ~isempty(o.featureNames), error('nirs4all:Argument', 'wavelengths and featureNames both describe the columns: give one of them'); end
if numel(sources) > 1 && ~(isempty(o.wavelengths) && isempty(o.featureNames)), error('nirs4all:Argument', 'wavelengths and featureNames describe one source'); end
matrices = cellfun(@(source) nirs4all.internal.matrix(source, 'X'), sources, 'UniformOutput', false);
described = cell(size(names));
for i = 1:numel(names)
    source = struct();
    if ~isempty(names{i}), source.name = names{i}; end
    if ~isempty(o.wavelengths), source.headers = num2cell(double(o.wavelengths)); source.unit = o.unit; end
    if ~isempty(o.featureNames), source.headers = jsondecode(nirs4all.internal.nameList(o.featureNames, 'featureNames')); end
    described{i} = source;
end
end
