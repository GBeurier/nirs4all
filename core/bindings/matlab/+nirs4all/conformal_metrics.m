function metrics = conformal_metrics(prediction, measured)
%CONFORMAL_METRICS Coverage and width of the intervals of nirs4all.predict_calibrated against measured values.
%   MEASURED is as in Predictions.with_measured. Without it, PREDICTION has its own. METRICS is a cell array with
%   one struct for each coverage: coverage, columns, unit_coverage, row_metrics and groups.
%
%   Example:
%     metrics = nirs4all.conformal_metrics(nirs4all.predict_calibrated(calibration, found), y);
%     metrics{1}.unit_coverage
if nargin < 2, measured = []; end
if ~isa(prediction, 'nirs4all.internal.Predictions') || isempty(prediction.calibration)
    error('nirs4all:Argument', 'These predictions have no calibration: use the result of nirs4all.predict_calibrated');
end
if ~isempty(measured), prediction = prediction.with_measured(measured); end
answer = nirs4all.internal.call('conformal_metrics', struct(), nirs4all.internal.object('calibration', prediction.calibration, 'predictions', prediction.source()));
metrics = nirs4all.internal.cells(answer);
end
