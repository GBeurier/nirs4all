function [report, nativeJson] = pipelineRobustness(model, data, scenarios, varargin)
%PIPELINEROBUSTNESS Errors of a model on DATA, as it is and after each change of its spectra.
%   MODEL is a run, or the path of its .n4a file. SCENARIOS is a cell array of structs with
%   kind ('spectral_noise', 'spectral_offset', 'spectral_slope', 'spectral_scale' or
%   'spectral_shift'), severity and seed, or with operator, an augmentation of Methods.
%   'mode' is 'clean_frozen' (by default: the model and the calibration stay),
%   'matched_recalibration' or 'structural_refit', which fits the recipe again on 'training'.
%   'calibration' is the result of calibratePipeline, or a struct with dataset and the options
%   of calibratePipeline. 'sliceBy' names metadata columns: each part has its own errors.
%   'sources' names the sources to change. 'partition', 'trainingIds' and 'operands' are
%   optional.
p = inputParser(); addParameter(p, 'mode', 'clean_frozen'); addParameter(p, 'partition', '');
addParameter(p, 'sliceBy', {}); addParameter(p, 'calibration', []); addParameter(p, 'training', []);
addParameter(p, 'sources', {}); addParameter(p, 'trainingIds', {}); addParameter(p, 'operands', []);
addParameter(p, 'methodsLibrary', ''); addParameter(p, 'cli', ''); parse(p, varargin{:}); options = p.Results;
training = ''; if ~isempty(options.training), training = nirs4all.datasetJSON(options.training); end
operands = ''; if ~isempty(options.operands), operands = nirs4all.nativeObjectJSON(options.operands); end
[names, texts] = nirs4all.auditJSON(options);
[report, nativeJson] = nirs4all.askModel('robustness-pipeline', model, ...
    [{'dataset', 'scenarios', 'sources', 'operands', 'training'} names], ...
    [{nirs4all.datasetJSON(data), nirs4all.nativeObjectJSON(scenarios), nirs4all.listJSON(options.sources), operands, training} texts], options);
end
