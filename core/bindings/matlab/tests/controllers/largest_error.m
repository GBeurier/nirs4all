function value = largest_error(measured, predicted)
%LARGEST_ERROR A metric: the largest error of all the rows and targets.
value = max(abs(measured(:) - predicted(:)));
end
