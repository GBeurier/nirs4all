function value = numbers(value)
%NUMBERS A decoded record with the numbers that JSON cannot write, which Core names as {"float": "nan"}.
if iscell(value)
    value = cellfun(@nirs4all.internal.numbers, value, 'UniformOutput', false);
elseif isstruct(value)
    if isscalar(value) && isequal(fieldnames(value), {'float'}) && ischar(value.float)
        value = str2double(value.float); return
    end
    for name = fieldnames(value).'
        for i = 1:numel(value), value(i).(name{1}) = nirs4all.internal.numbers(value(i).(name{1})); end
    end
end
end
