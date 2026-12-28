function value = fromJSON(text, varargin)
%FROMJSON Decode JSON as jsondecode does, with correctly rounded numbers.
%   VALUE = nirs4all.internal.fromJSON(TEXT, ...) has the structure of
%   jsondecode(TEXT, ...). Octave's jsondecode returns many doubles one or two
%   units in the last place off, so each number is parsed by sscanf instead and
%   jsondecode only sees its position in the document.
%
%   The decoded value keeps the usual limits of jsondecode: null in a numeric
%   array becomes NaN, a one-element array becomes a scalar, integers above
%   2^53 are rounded and keys become valid field names. Read the
%   text, nirs4all.native_json(answer), when these matter.
text = char(text); text = text(:).';
% Escaped characters cannot end a string: hide them before pairing the quotes.
plain = text;
if any(plain == '\'), plain = regexprep(plain, '\\.', '__'); end
inString = mod(cumsum(plain == '"'), 2) == 1;
isNumber = ~inString & ((plain >= '0' & plain <= '9') | plain == '-' | plain == '+' | ...
    plain == '.' | plain == 'e' | plain == 'E');
opens = isNumber & ~[false isNumber(1:end-1)];
starts = opens & ((plain >= '0' & plain <= '9') | plain == '-');   % not the e of true or false
first = find(starts); count = numel(first);
if count == 0, value = jsondecode(text, varargin{:}); return; end
run = cumsum(opens); numeric = starts(opens);
kept = isNumber; kept(isNumber) = numeric(run(isNumber));
digits = plain; digits(~kept) = ' ';
numbers = sscanf(digits, '%f');
if numel(numbers) ~= count
    error('nirs4all:JSON', 'Invalid number in JSON text');
end
% Replace every number by its index, padded to one width by an offset.
offset = 10 ^ numel(sprintf('%d', count)); width = numel(sprintf('%d', offset));
before = cumsum(starts);
shift = (1:numel(plain)) - cumsum(kept) + before * width;
indexed = repmat(' ', 1, shift(end));
indexed(shift(~kept)) = text(~kept);
labels = reshape(sprintf('%d', offset + (1:count)), width, []);
ends = shift(first);
positions = bsxfun(@plus, ends - width, (1:width).');
indexed(positions(:)) = labels(:);
value = restore(jsondecode(indexed, varargin{:}), numbers, offset);
end

function value = restore(value, numbers, offset)
if isnumeric(value)
    known = value > offset;   % not NaN, nor a Boolean stored as a number
    value(known) = numbers(value(known) - offset);
elseif iscell(value)
    for i = 1:numel(value), value{i} = restore(value{i}, numbers, offset); end
elseif isstruct(value)
    names = fieldnames(value);
    for i = 1:numel(value)
        for j = 1:numel(names)
            value(i).(names{j}) = restore(value(i).(names{j}), numbers, offset);
        end
    end
end
end
