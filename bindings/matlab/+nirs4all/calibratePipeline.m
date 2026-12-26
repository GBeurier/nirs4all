function calibration = calibratePipeline(model, data, options, varargin)
%CALIBRATEPIPELINE Calibrate the intervals or class sets of the model of a recipe.
%   MODEL is a run, or the path of its .n4a file. DATA is a labelled dataset that the model
%   never saw. OPTIONS is a struct with coverages, multi_target_policy, small_sample_policy,
%   unit, group_by and training_unit_ids, as for calibratePredictions; coverages is 0.9 by
%   default. 'partition' reads one partition of DATA. 'archive' names a new .n4a file that
%   holds the model and its calibration, when MODEL is a file.
if nargin < 3, options = struct(); end
p = inputParser(); addParameter(p, 'partition', ''); addParameter(p, 'archive', '');
addParameter(p, 'methodsLibrary', ''); addParameter(p, 'cli', ''); parse(p, varargin{:});
partition = ''; if ~isempty(p.Results.partition), partition = jsonencode(p.Results.partition); end
[calibration, nativeJson] = nirs4all.askModel('conformal-pipeline', model, {'dataset', 'partition', 'options'}, ...
    {nirs4all.datasetJSON(data), partition, nirs4all.calibrationOptionsJSON(options)}, p.Results);
calibration.native_json = nativeJson;
end
