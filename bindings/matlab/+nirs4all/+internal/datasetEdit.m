function data = datasetEdit(data, name, options, X, bands)
%DATASETEDIT Edit the declarations, keeping the matrices in Octave.
matrices = nirs4all.internal.datasetMatrices(data);
if nargin >= 4
    [options.sources, more] = nirs4all.internal.datasetSources(X);
    if nargin >= 5
        if ~isempty(bands.wavelengths)
            options.wavelengths = bands.wavelengths;
            if isnumeric(options.wavelengths), options.wavelengths = num2cell(options.wavelengths); end
        end
        if ~isempty(bands.unit), options.unit = bands.unit; end
        if ~isempty(bands.feature_names), options.feature_names = bands.feature_names; end
    end
    options.shapes = cellfun(@size, more, 'UniformOutput', false);
end
request = struct('view', data.view, 'options', options);
answer = nirs4all.internal.call(name, struct(), nirs4all.internal.toJSON(request, true));
if ~isempty(answer.warning), warning('nirs4all:Dataset', '%s', answer.warning); end
if ~isempty(answer.earlier), warning('nirs4all:Dataset', '%s', answer.earlier); end
if nargin >= 4
    for i = 1:numel(answer.order)
        part = answer.order(i); rows = more{part.source + 1};
        if ~isempty(part.columns), rows = rows(:, part.columns + 1); end
        matrices{i} = [matrices{i}; rows];
    end
end
data.matrices = matrices; data.view = answer.view; data.record = '';
end
