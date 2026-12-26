function options = snake(options)
%SNAKE The struct or the pairs OPTIONS with the names of Core: nTrials is n_trials.
if iscell(options)
    if mod(numel(options), 2), error('nirs4all:Argument', 'Give the options in pairs: a name and a value'); end
    pairs = options; options = struct();
    for i = 1:2:numel(pairs), options.(pairs{i}) = pairs{i + 1}; end
end
for name = fieldnames(options).'
    new = lower(regexprep(name{1}, '([a-z0-9])([A-Z])', '$1_$2'));
    if strcmp(new, name{1}), continue; end
    value = options.(name{1}); options = rmfield(options, name{1}); options.(new) = value;
end
end
