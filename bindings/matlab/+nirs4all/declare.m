function data = declare(data, varargin)
%DECLARE Set repetition, aggregate, groups, independentUnitIds, identity, taskType, signalType or headerUnit.
%   data = nirs4all.declare(data, 'repetition', 'leaf', 'signalType', 'absorbance', 'src', 1)
options = nirs4all.internal.snake(varargin);
if isfield(options, 'src'), options.src = options.src - 1; end
data = nirs4all.internal.datasetEdit(data, 'declare', options);
end
