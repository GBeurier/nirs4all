function [fields, lists] = selection(selector, include_augmented)
%SELECTION The options of a question for the rows that a user selects. A list of values goes beside the record.
short = {}; lists = {}; [names, values] = nirs4all.internal.named(selector, 'selector');
for i = 1:numel(names)
    value = values{i};
    if iscell(value) || ~ischar(value) && numel(value) > 1, lists = [lists {['selector.' names{i}], value}]; %#ok<AGROW>
    else, short = [short {names{i}, nirs4all.internal.toJSON(value, true)}]; end %#ok<AGROW>
end
fields = {'selector', nirs4all.internal.object(short{:})};
if nargin > 1, fields = [fields {'include_augmented', jsonencode(logical(include_augmented))}]; end
end
