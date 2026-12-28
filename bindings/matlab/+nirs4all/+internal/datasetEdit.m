function data = datasetEdit(data, name, options, X)
%DATASETEDIT Edit the declarations, keeping the matrices in Octave.
matrices = nirs4all.internal.datasetMatrices(data);
if nargin == 4
    if isstruct(X), X = struct2cell(X).'; elseif isa(X, 'containers.Map'), X = X.values(); else, X = {X}; end
    more = cellfun(@(m) nirs4all.internal.matrix(m, 'X'), X, 'UniformOutput', false);
    options.shapes = cellfun(@size, more, 'UniformOutput', false);
end
request = struct('view', data.view, 'change', name, 'options', options);
answer = nirs4all.internal.call('dataset-view', struct(), nirs4all.internal.toJSON(request, true));
if ~isempty(answer.warning), warning('nirs4all:Dataset', '%s', answer.warning); end
if ~isempty(answer.earlier), warning('nirs4all:Dataset', '%s', answer.earlier); end
if nargin == 4, matrices = cellfun(@vertcat, matrices, more, 'UniformOutput', false); end
data.matrices = matrices; data.view = answer.view; data.record = '';
end
