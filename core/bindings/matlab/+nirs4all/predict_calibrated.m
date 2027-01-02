function found = predict_calibrated(calibration, prediction)
%PREDICT_CALIBRATED Predictions with their intervals, or with the classes that each sample can have.
%   CALIBRATION is the untouched result of nirs4all.calibrate or nirs4all.calibrate_predictions, or the path of a
%   .n4a file that holds one. PREDICTION is the result of nirs4all.predict or of nirs4all.predictions. Its metadata
%   has the columns of the units and of the groups of the calibration.
%
%   Example:
%     calibration = nirs4all.calibrate(result, struct('X', Xheld, 'y', yheld));
%     found = nirs4all.predict_calibrated(calibration, nirs4all.predict(result, X));
%     found.intervals
if nirs4all.internal.isPath(calibration), text = nirs4all.internal.pathJSON(calibration); else, text = nirs4all.internal.untouched(calibration); end
if ~isa(prediction, 'nirs4all.internal.Predictions')
    error('nirs4all:Argument', 'The prediction is the result of nirs4all.predict or of nirs4all.predictions');
end
found = prediction.calibrated(text);
end
