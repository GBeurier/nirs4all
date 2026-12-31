function value = numbers(value)
if iscell(value)
    value = cellfun(@nirs4all.internal.numbers, value, 'UniformOutput', false);
elseif isstruct(value) && isscalar(value)
    if isequal(fieldnames(value), {'float'}) && ischar(value.float)
        switch value.float
            case 'nan', value = NaN;
            case 'inf', value = Inf;
            case '-inf', value = -Inf;
        end
    else
        value = structfun(@nirs4all.internal.numbers, value, 'UniformOutput', false);
    end
end
end
