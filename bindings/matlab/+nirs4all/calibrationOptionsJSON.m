function text = calibrationOptionsJSON(options)
%CALIBRATIONOPTIONSJSON JSON text of the options of a calibration. A list of one item stays a list.
if ischar(options), text = options; return; end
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
