function [result, nativeJson] = applyCalibration(calibration, rows, varargin)
%APPLYCALIBRATION Intervals or class sets of new predictions, with their coverage when
%   ROWS holds truth. CALIBRATION comes from calibratePredictions, or is its JSON text.
p = inputParser(); addParameter(p, 'cli', ''); parse(p, varargin{:});
if isstruct(calibration), calibration = calibration.native_json; end
record = ['{"rows":' nirs4all.datasetJSON(rows) ',"calibration":' char(calibration) '}'];
[result, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'conformal-predictions', record, struct());
end
