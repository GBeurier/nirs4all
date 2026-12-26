function [tables, nativeJson] = pipelineTransform(model, X, step, varargin)
%PIPELINETRANSFORM New rows after the fitted steps of a model.
%   MODEL is a run, the model of a transfer, or the path of a .n4a file. The rows are X with
%   'sampleIds' and 'metadata', or 'dataset' with [] for X. Without STEP, or with '', TABLES has
%   the rows as each model of the pipeline reads them. STEP is the name or the node of one of
%   nirs4all.pipelineResults(run, 'steps'). TABLES is a cell array of structs with node, name,
%   branch, sample_ids, values, and in sources the names and the wavelengths of the columns.
if nargin < 3, step = ''; end
p = inputParser(); addParameter(p, 'sampleIds', {}); addParameter(p, 'metadata', []);
addParameter(p, 'dataset', []); addParameter(p, 'methodsLibrary', ''); addParameter(p, 'cli', '');
parse(p, varargin{:}); options = p.Results;
if isa(model, 'nirs4all.FittedModel')
    if isempty(options.methodsLibrary), options.methodsLibrary = model.methodsLibrary; end
    if isempty(options.cli), options.cli = model.coreCli; end
    path = [tempname() '.n4a']; model.export(path); cleanup = onCleanup(@() delete(path)); %#ok<NASGU>
    model = path;
end
[names, texts] = nirs4all.rowsJSON(X, options);
if ~isempty(step), names{end+1} = 'step'; texts{end+1} = nirs4all.nativeJSON(step); end
[answer, nativeJson] = nirs4all.askModel('pipeline-transform', model, names, texts, options);
tables = nirs4all.asCells(answer.tables);
for k = 1:numel(tables)
    tables{k}.sample_ids = cellstr(tables{k}.sample_ids);
    tables{k}.sources = nirs4all.asCells(tables{k}.sources);
end
end
