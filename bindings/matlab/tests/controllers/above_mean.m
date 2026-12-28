function made = above_mean()
made = nirs4all.controller('fit', @(x, y) mean(y), 'keep', @(level, x, y) y > level);
end
