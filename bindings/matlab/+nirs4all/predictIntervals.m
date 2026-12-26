function [result, nativeJson] = predictIntervals(model, data, calibration, varargin)
%PREDICTINTERVALS Intervals or class sets of the predictions of a model on DATA, with their
%   coverage when DATA has targets. CALIBRATION comes from calibratePipeline. A .n4a file that
%   holds its calibration does not need it. 'partition' reads one partition of DATA.
known = '';
if nargin > 2 && ~isempty(calibration)
    known = calibration; if isstruct(calibration), known = calibration.native_json; end
end
p = inputParser(); addParameter(p, 'partition', '');
addParameter(p, 'methodsLibrary', ''); addParameter(p, 'cli', ''); parse(p, varargin{:});
partition = ''; if ~isempty(p.Results.partition), partition = jsonencode(p.Results.partition); end
[result, nativeJson] = nirs4all.askModel('conformal-pipeline', model, {'dataset', 'partition', 'calibration'}, ...
    {nirs4all.datasetJSON(data), partition, known}, p.Results);
end
