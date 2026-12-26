function columns = trainingColumns(data, trained, varargin)
%TRAININGCOLUMNS Columns of DATA that hold the bands of a training, in its order.
%   DATA is a dataset with other or more columns. TRAINED is a run, or the dataset of a
%   training. COLUMNS has one row vector of places from 1 for each source of DATA. A band
%   that is missing is refused.
p = inputParser(); addParameter(p, 'cli', ''); parse(p, varargin{:}); cli = p.Results.cli;
if isa(trained, 'nirs4all.NativePipeline')
    name = 'model'; text = trained.nativeJson;
    if isempty(cli), cli = trained.coreCli; end
else
    name = 'trained'; text = nirs4all.datasetJSON(trained);
end
record = nirs4all.requestJSON('given', nirs4all.datasetJSON(data), name, text);
answer = nirs4all.workflowCli(cli, 'training-columns', record, struct());
nirs4all.showWarnings(answer);
columns = answer.columns;
if ~iscell(columns), columns = num2cell(columns, 2).'; end
columns = cellfun(@(places) places(:).' + 1, columns(:).', 'UniformOutput', false);
end
