function expected = multimodal_fixture(directory)
% Four-source inputs of nirs4all.MultimodalPredictor, derived from the spectra
% of fixtures/workflow_dense.json: train.json, predict.json, recipe.json, and
% expected.json. The expected predictions are computed here with plain linear
% algebra, not by the SDK.
here = fileparts(mfilename('fullpath'));
record = nirs4all.fromNativeJSON(fileread(fullfile(here, 'fixtures', 'workflow_dense.json')));
X = record.dataset.sources(1).array.values; y = record.dataset.y.values(:); n = numel(y);
levels = {'A', ['caf' native2unicode(uint8([195 169]), 'UTF-8')]};
train = cohort(X, levels(1 + mod(0:n-1, 2)));
% New rows; the last category was never seen in training.
query = cohort(X([4 9 1 12], :) * 1.1 - 0.05, {levels{2}, levels{1}, levels{1}, 'unseen'});
ids = arrayfun(@(i) sprintf('train.%d', i), 1:n, 'UniformOutput', false);
newIds = {'new.d', 'new.a', 'new.c', 'new.b'};
write(directory, 'train.json', document(train, ids, y, 'train', false));
write(directory, 'predict.json', document(query, newIds, [], 'predict', false));
% The same cohort written by another host: reversed members, text numbers.
write(directory, 'predict-rewritten.json', document(query, newIds, [], 'predict', true));
write(directory, 'recipe.json', ['{"schema_version":1,"fusion":"early",' ...
    '"source_order":["nir","image","series","metadata"],"encoders":{' ...
    '"nir":{"kind":"standard_scaler","with_mean":true,"with_std":true},' ...
    '"image":{"kind":"tensor_pca","n_components":2,"whiten":false,"random_state":17},' ...
    '"series":{"kind":"tensor_pca","n_components":2,"whiten":false,"random_state":17},' ...
    '"metadata":{"kind":"column_transformer","numeric_columns":[0],"categorical_columns":[1],' ...
    '"with_mean":true,"with_std":true,"handle_unknown":"ignore","sparse_output":false,"drop":null}},' ...
    '"source_weights":{"nir":1.0,"image":0.5,"series":1.0,"metadata":1.0},' ...
    '"model":{"method_id":"models.regularized.ridge",' ...
    '"params":{"alpha":0.75,"center_x":true,"center_y":true,"scale_x":false}}}']);

% Each encoder is fitted on the training rows; ridge then sees the weighted blocks.
[nir, nirNew] = standardize(train.nir, query.nir);
[image, imageNew] = pca(train.image, query.image, 2);
[series, seriesNew] = pca(train.series, query.series, 2);
[number, numberNew] = standardize(train.number, query.number);
onehot = @(names) [strcmp(names(:), levels{1}) strcmp(names(:), levels{2})];
Z = [nir 0.5 * image series number onehot(train.category)];
Q = [nirNew 0.5 * imageNew seriesNew numberNew onehot(query.category)];
center = mean(Z); Zc = Z - center;
coefficients = (Zc.' * Zc + 0.75 * eye(size(Z, 2))) \ (Zc.' * (y - mean(y)));
expected = struct('sample_ids', {newIds(:)}, 'target_names', {{'y'}}, ...
    'values', mean(y) + (Q - center) * coefficients);
write(directory, 'expected.json', nirs4all.nativeJSON(struct('sample_ids', {newIds}, ...
    'target_names', {{'y'}}, 'values', {num2cell(expected.values.')})));
end

function data = cohort(X, category)
% One row per sample; tensors are flattened with the last axis first.
data.nir = X; data.number = X(:, 4); data.category = category;
[c, w, h] = ndgrid(1:3, 1:3, 1:2);
data.image = sin(0.7 * h(:).' + 0.4 * w(:).' .* X(:, 2) + c(:).' .* X(:, 6));
[variable, time] = ndgrid(1:2, 1:5);
data.series = cos(0.3 * time(:).' .* X(:, 1) + variable(:).' .* X(:, 5));
end

function text = document(data, ids, y, partition, rewritten)
n = numel(ids); numbers = @(v) nirs4all.nativeJSON(v);
rows = @(encode) ['[' strjoin(arrayfun(encode, 1:n, 'UniformOutput', false), ',') ']'];
if rewritten
    cell2 = @(i) sprintf('["%.17e",%s]', data.number(i), jsonencode(data.category{i}));
else
    cell2 = @(i) sprintf('[%s,%s]', numbers(data.number(i)), jsonencode(data.category{i}));
end
grid = @(f, last) arrayfun(@(k) f(last * (k - 1) + (1:last)), 1:numel(f) / last, 'UniformOutput', false);
tensor = @(f, last) ['[' strjoin(cellfun(numbers, grid(f, last), 'UniformOutput', false), ',') ']'];
image = @(i) ['[' tensor(data.image(i, 1:9), 3) ',' tensor(data.image(i, 10:18), 3) ']'];
names = jsonencode(ids);
sources = { ...
    source('nir', 'signal_1d', '["sample","wavelength"]', names, 'null', '{"wavelength":"nm"}', ...
        ['{"wavelength":' numbers(900 + 100 * (0:6)) '}'], [n 7], 'float64', ...
        rows(@(i) numbers(data.nir(i, :))), rewritten), ...
    source('image', 'rgb_image', '["sample","height","width","channel"]', names, 'null', ...
        '{"height":"px","width":"px"}', '{"channel":["R","G","B"]}', [n 2 3 3], 'float64', rows(image), rewritten), ...
    source('series', 'series_mv', '["sample","time","variable"]', names, 'null', '{"time":"s"}', ...
        '{"time":[0,1,2,3,4],"variable":["a","b"]}', [n 5 2], 'float64', ...
        rows(@(i) tensor(data.series(i, :), 2)), rewritten), ...
    source('metadata', 'tabular_mixed', '["sample","column"]', names, '["measurement","category"]', ...
        '{}', '{}', [n 2], 'object', rows(cell2), rewritten)};
if isempty(y)
    target = 'null';
else
    target = sprintf('{"dtype":"float64","shape":[%d],"values":%s}', n, numbers(y(:).'));
end
fields = {'"schema":"nirs4all.multimodal-dataset"', '"schema_version":1', '"name":"four-sources"', ...
    ['"sample_ids":' names], ['"sources":[' strjoin(sources, ',') ']'], ['"y":' target], '"groups":null', ...
    '"target_names":["y"]', sprintf('"partitions":{"dtype":"<U7","shape":[%d],"values":%s}', n, ...
    jsonencode(repmat({partition}, 1, n)))};
absent = ['[' strjoin(repmat({'null'}, 1, n), ',') ']'];
outer = {'"schema":"nirs4all.dataset.v1"', '"schema_version":1', ['"origin_ids":' names], ...
    ['"fold_ids":' absent], ['"dataset":' object(fields, rewritten)]};
text = object(outer, rewritten);
end

function text = source(name, representation, axes, ids, features, units, coordinates, shape, dtype, values, rewritten)
text = object({['"name":"' name '"'], ['"sample_ids":' ids], ['"representation_id":"' representation '"'], ...
    ['"axes":' axes], ['"feature_names":' features], ['"axis_units":' units], ['"axis_coordinates":' coordinates], ...
    ['"array":' object({['"dtype":"' dtype '"'], ['"shape":' nirs4all.nativeJSON(shape)], ['"values":' values]}, ...
    rewritten)]}, rewritten);
end

function text = object(fields, reversed)
if reversed, fields = fliplr(fields); end
text = ['{' strjoin(fields, ',') '}'];
end

function [a, b] = standardize(a, b)
% Column z-scores with the population deviation of the training rows.
center = mean(a); scale = std(a, 1);
a = (a - center) ./ scale; b = (b - center) ./ scale;
end

function [a, b] = pca(a, b, components)
center = mean(a); [~, ~, V] = svd(a - center, 'econ');
a = (a - center) * V(:, 1:components); b = (b - center) * V(:, 1:components);
end

function write(directory, name, text)
fid = fopen(fullfile(directory, name), 'wb'); assert(fid >= 0);
fwrite(fid, unicode2native(text, 'UTF-8'), 'uint8'); fclose(fid);
end
