function answer = applyCalibration(calibration, values, names, o, view)
%APPLYCALIBRATION Ask for the cells, intervals or metrics of the same predictions.
archive = ''; text = '';
if nirs4all.internal.isPath(calibration), archive = nirs4all.internal.fullPath(calibration);
else, text = nirs4all.internal.untouched(calibration); end
given = nirs4all.internal.optional(o.given_ids, @(ids) nirs4all.internal.nameList(ids, 'sample_ids'));
rows = nirs4all.internal.predictedRows(values, names, o.y_true, o);
columns = ''; if isfield(o, 'calibration_columns'), columns = o.calibration_columns; end
answer = nirs4all.internal.call('apply_calibration', struct('archive', archive), nirs4all.internal.object( ...
    'rows', rows, 'given_ids', given, 'calibration', text, 'view', jsonencode(view), 'calibration_columns', columns));
nirs4all.internal.warn(answer);
end
