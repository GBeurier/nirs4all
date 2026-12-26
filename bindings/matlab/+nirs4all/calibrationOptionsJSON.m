function text = calibrationOptionsJSON(options)
%CALIBRATIONOPTIONSJSON JSON text of the options of a calibration, with the usual choices for
%   the missing ones: coverage 0.9, 'marginal' targets and 'error' for a small sample.
if ischar(options), text = options; return; end
usual = struct('coverages', 0.9, 'multi_target_policy', 'marginal', 'small_sample_policy', 'error');
for name = fieldnames(usual).'
    if ~isfield(options, name{1}), options.(name{1}) = usual.(name{1}); end
end
names = fieldnames(options).'; texts = cell(size(names));
for k = 1:numel(names)
    if any(strcmp(names{k}, {'coverages', 'group_by', 'training_ids', 'training_unit_ids'}))
        texts{k} = nirs4all.listJSON(options.(names{k}));
    else
        texts{k} = nirs4all.nativeJSON(options.(names{k}));
    end
end
members = [names; texts]; text = nirs4all.requestJSON(members{:});
end
