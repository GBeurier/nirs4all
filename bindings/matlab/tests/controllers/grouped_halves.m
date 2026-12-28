function made = grouped_halves()
made = nirs4all.controller('split', @halves);
end

function folds = halves(x, y, params, info)
odd = mod(info.groups, 2) == 1;
folds = {struct('train', find(odd), 'validation', find(~odd)), struct('train', find(~odd), 'validation', find(odd))};
end
