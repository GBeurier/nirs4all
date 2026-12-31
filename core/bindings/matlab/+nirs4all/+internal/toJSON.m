function text = toJSON(value, nanAsNull)
%TOJSON Encode a host value as JSON without losing precision or shape.
%   TEXT = nirs4all.internal.toJSON(VALUE) writes every double with 17 significant
%   digits and every integer-class element exactly. Octave's jsonencode is not
%   used for numbers: it writes magnitudes below 2^-52 as 0 and integral
%   doubles from 2^63 on as -9223372036854775808.
%   Use cells for explicit arrays (including one-element arrays) and structs
%   for JSON objects, or a containers.Map when a key such as a sample ID is not
%   a field name. A vector becomes a flat array; nirs4all.internal.matrixJSON keeps
%   the rows of a one-row or one-column matrix. An array with more than two
%   dimensions has one nested array per dimension.
%
%   NaN and Inf are refused. nirs4all.internal.toJSON(VALUE, true) writes NaN as
%   null, for documents decoded from JSON, where null became NaN.
if nargin < 2, nanAsNull = false; end
encode = @(item) nirs4all.internal.toJSON(item, nanAsNull);
if isstruct(value) && isscalar(value)
    keys = fieldnames(value);
    fields = cell(1, numel(keys));
    for i = 1:numel(keys)
        fields{i} = [jsonencode(keys{i}) ':' encode(value.(keys{i}))];
    end
    text = ['{' strjoin(fields, ',') '}'];
elseif isa(value, 'containers.Map')
    keys = value.keys(); fields = cell(1, numel(keys));
    for i = 1:numel(keys)
        fields{i} = [jsonencode(keys{i}) ':' encode(value(keys{i}))];
    end
    text = ['{' strjoin(fields, ',') '}'];
elseif iscell(value) || isstruct(value)
    if isstruct(value), value = num2cell(value); end
    parts = cellfun(encode, value(:).', 'UniformOutput', false);
    text = ['[' strjoin(parts, ',') ']'];
elseif isnumeric(value) && ~isempty(value)
    if ~isreal(value) || any(isinf(value(:))) || ...
            (~nanAsNull && any(isnan(value(:))))
        error('nirs4all:JSON', 'Expected finite real numbers');
    end
    if ~ismatrix(value)
        text = tensorJSON(value, size(value), encode);
    elseif isscalar(value)
        text = nirs4all.internal.matrixJSON(value);
        text = text(3:end-2);
    elseif isvector(value)
        text = nirs4all.internal.matrixJSON(value(:).');
        text = text(2:end-1);
    else
        text = nirs4all.internal.matrixJSON(value);
    end
else
    text = jsonencode(value);
end
end

function text = tensorJSON(value, shape, encode)
% One nested array per dimension, also for dimensions of size one.
if numel(shape) == 1
    parts = arrayfun(encode, value(:).', 'UniformOutput', false);
else
    value = reshape(value, shape(1), []);
    parts = arrayfun(@(i) tensorJSON(value(i, :), shape(2:end), encode), 1:shape(1), 'UniformOutput', false);
end
text = ['[' strjoin(parts, ',') ']'];
end
