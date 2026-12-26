function [result, nativeJson] = applyCalibration(calibration, rows, varargin)
%APPLYCALIBRATION Intervals or class sets of new predictions, with their coverage when
%   ROWS holds truth. CALIBRATION comes from calibratePredictions, is its JSON text, or is
%   the path of the .n4a that holds it.
p = inputParser(); addParameter(p, 'cli', ''); parse(p, varargin{:});
if isstruct(calibration), calibration = calibration.native_json; end
calibration = strtrim(char(calibration)); flags = struct();
record = ['{"rows":' nirs4all.datasetJSON(rows)];
if ~isempty(calibration) && calibration(1) == '{'
    record = [record ',"calibration":' calibration];
else
    flags.archive = calibration;
end
[result, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'conformal-predictions', [record '}'], flags);
end
