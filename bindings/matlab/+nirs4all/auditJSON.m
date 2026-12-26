function [names, texts] = auditJSON(options)
%AUDITJSON Members of a robustness request that say how the errors are read.
calibrated = ''; plan = ''; partition = ''; known = options.calibration;
if isstruct(known) && isfield(known, 'dataset')
    own = ''; if isfield(known, 'partition'), own = jsonencode(known.partition); known = rmfield(known, 'partition'); end
    plan = nirs4all.requestJSON('dataset', nirs4all.datasetJSON(known.dataset), 'partition', own, ...
        'options', nirs4all.calibrationOptionsJSON(rmfield(known, 'dataset')));
elseif isstruct(known)
    calibrated = known.native_json;
else
    calibrated = known;
end
if ~isempty(options.partition), partition = jsonencode(options.partition); end
names = {'mode', 'partition', 'slice_by', 'training_ids', 'calibration', 'calibrated'};
texts = {jsonencode(options.mode), partition, nirs4all.listJSON(options.sliceBy), ...
    nirs4all.listJSON(options.trainingIds), plan, calibrated};
end
