function options = options(known, given)
%OPTIONS The fields of KNOWN with the values of the pairs GIVEN: a name and a value.
if mod(numel(given), 2) || ~iscellstr(given(1:2:end)) %#ok<ISCLSTR>
    error('nirs4all:Argument', 'Give the options in pairs: a name and a value');
end
options = known;
for i = 1:2:numel(given)
    if ~isfield(known, given{i})
        error('nirs4all:Argument', 'There is no option %s: the options are %s', given{i}, strjoin(fieldnames(known).', ', '));
    end
    options.(given{i}) = given{i + 1};
end
end
