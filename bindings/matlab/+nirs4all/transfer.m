function model = transfer(source, dataset, newModel, varargin)
%TRANSFER Keep the fitted steps of a model and fit its last model once on DATASET.
%   SOURCE is a run, what loadModel reads, or the path of a .n4a file. NEWMODEL is a step of
%   the recipe language, such as struct('model', struct('class', 'n4m:models.regularized.ridge')),
%   in place of the last model. MODEL is a FittedModel.
if nargin < 3, newModel = []; end
if isstruct(source), source = nirs4all.pipelineModel(source); end
if ischar(source), source = nirs4all.loadModel(source); end
if isempty(source), error('nirs4all:Pipeline', 'The file holds no model of a run or of a transfer'); end
model = nirs4all.retrainModel(source, dataset, 'transfer', newModel, varargin{:});
end
