function [explanation, nativeJson] = pipelineExplain(model, X, options, varargin)
%PIPELINEEXPLAIN SHAP values of the predictions, as a nirs4all.explanation.v1 record.
%   MODEL is a run, or the path of its .n4a file. OPTIONS is a struct with method, baseline,
%   n_background, group_width and the other options of the explanation, whose lists are cell
%   arrays and whose places start at 0. The rows are X with 'sampleIds' and 'metadata', or
%   'dataset' with [] for X.
if nargin < 3 || isempty(options), options = struct(); end
p = inputParser(); addParameter(p, 'sampleIds', {}); addParameter(p, 'metadata', []);
addParameter(p, 'dataset', []); addParameter(p, 'methodsLibrary', ''); addParameter(p, 'cli', '');
parse(p, varargin{:});
[names, texts] = nirs4all.rowsJSON(X, p.Results);
[explanation, nativeJson] = nirs4all.askModel('pipeline-explain', model, [names {'options'}], ...
    [texts {nirs4all.nativeObjectJSON(options)}], p.Results);
end
