function options = selection(pairs)
%SELECTION Keep column names as given.
if mod(numel(pairs), 2), error('nirs4all:Argument', 'Give the selector as name and value pairs'); end
options = struct('selector', struct());
for i = 1:2:numel(pairs)
    if strcmp(pairs{i}, 'includeAugmented'), options.include_augmented = pairs{i+1};
    else, options.selector.(pairs{i}) = pairs{i+1}; end
end
end
