function text = reportLine(row)
%REPORTLINE The texts and the numbers of a row of the report.
texts = {};
for name = fieldnames(row).'
    value = row.(name{1});
    if isempty(value) || ~(ischar(value) || isnumeric(value) && isscalar(value)), continue; end
    if isnumeric(value), value = sprintf('%.5g', value); end
    texts{end+1} = [name{1} '=' value]; %#ok<AGROW>
end
text = strjoin(texts, ', ');
end
