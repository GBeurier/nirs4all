function text = nativeJSON(value, nanAsNull)
%NATIVEJSON Encode a host value as JSON without losing precision or shape.
%   TEXT = nirs4all.nativeJSON(VALUE) writes every double with 17 significant
%   digits and every integer-class element exactly. Octave's jsonencode is not
%   used for numbers: it writes magnitudes below 2^-53 as 0 and integral
%   doubles from 2^63 on as -9223372036854775808.
%   Use cells for explicit arrays (including one-element arrays) and structs
%   for JSON objects, or a containers.Map when a key such as a sample ID is not
%   a field name. A vector becomes a flat array; nirs4all.matrixJSON keeps
%   the rows of a one-row or one-column matrix.
%
%   NaN and Inf are refused. nirs4all.nativeJSON(VALUE, true) writes NaN as
%   null, for documents decoded from JSON, where null became NaN.
if nargin < 2, nanAsNull = false; end
encode = @(item) nirs4all.nativeJSON(item, nanAsNull);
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
    if ~isreal(value) || ~ismatrix(value) || any(isinf(value(:))) || ...
            (~nanAsNull && any(isnan(value(:))))
        error('nirs4all:NativeJSON', 'Expected finite real numbers');
    end
    if isscalar(value)
        text = nirs4all.matrixJSON(value);
        text = text(3:end-2);
    elseif isvector(value)
        text = nirs4all.matrixJSON(value(:).');
        text = text(2:end-1);
    else
        text = nirs4all.matrixJSON(value);
    end
else
    text = jsonencode(value);
end
end
