function made = mean_line()
%MEAN_LINE The mean of the training targets, whatever the spectra.
made = nirs4all.controller('fit', @(x, y) mean(y, 1), 'predict', @(level, x) repmat(level, size(x, 1), 1));
end
