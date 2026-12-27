function made = row_offset()
made = nirs4all.controller('fit', @learn, 'predict', @(level, x, info) level + str2double(info.metadata.offset));
end

function level = learn(x, y, params, info)
assert(strcmp(info.axis{1}, 'nm') && numel(unique(info.groups)) * 2 == size(x, 1));
level = mean(y - str2double(info.metadata.offset)) + info.axis{2}(1);
end
