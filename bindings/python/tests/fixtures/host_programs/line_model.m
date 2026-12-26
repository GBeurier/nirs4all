function answer = line_model(action, first, second, third)
%LINE_MODEL Least squares with an intercept and a ridge, for the tests of the Octave program.
if strcmp(action, 'fit')
    x = first; y = second; alpha = third.alpha;
    printf('printed by a library\n');
    answer.draw = rand() + randn();
    answer.mean_x = mean(x, 1); answer.mean_y = mean(y, 1);
    x = x - answer.mean_x;
    answer.slope = (x.' * x + alpha * eye(size(x, 2))) \ (x.' * (y - answer.mean_y));
else
    answer = (second - first.mean_x) * first.slope + first.mean_y;
end
end
