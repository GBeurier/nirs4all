function made = column(name, values)
%COLUMN The cells of a user as a column of a frame. '', NaN and [] are missing.
%   MADE has kind ('f64', 'int', 'bool' or 'text'), cells, which are numbers, bytes or the codes of texts, and words,
%   the texts of these codes. A list with cells of several kinds is no column: MADE is then its JSON.
%   The NAME says how to read whole numbers. Those of a measured or predicted value stay f64. Elsewhere, as in the
%   metadata, they are labels, so that 10 is the class or the group 10, and not 10.0.
if ~iscell(values) && ~isnumeric(values) && ~islogical(values), values = texts(values); end
values = values(:); missing = false(size(values));
measured = ~isempty(regexp(name, '^(target|measured|predicted|residual|probability|lower|upper)(\.|$)', 'once'));
if iscell(values) && ~iscellstr(values) %#ok<ISCLSTR>
    kinds = cellfun(@kindOf, values, 'UniformOutput', false); missing = strcmp(kinds, ''); known = unique(kinds(~missing));
    if numel(known) > 1 || any(strcmp(known, 'other')), made = nirs4all.internal.list(values); return; end
    if any(strcmp(known, 'text')), values(missing) = {''}; values = cellfun(@char, values, 'UniformOutput', false);
    elseif any(strcmp(known, 'bool')), values(missing) = {false}; values = logical(cellfun(@double, values));
    else, values(missing) = {NaN}; values = cellfun(@double, values); measured = false; end
elseif isinteger(values) && any(abs(double(values)) >= 2^53)
    values = arrayfun(@(one) nirs4all.internal.toJSON(one), values, 'UniformOutput', false);
end
if iscell(values)
    values(cellfun(@isempty, values)) = {''}; [words, ~, codes] = unique(values); codes = uint32(codes(:) - 1);
    codes(ismember(codes, find(strcmp(words, '')) - 1)) = intmax('uint32');
    made = struct('kind', 'text', 'cells', codes, 'words', {reshape(words, 1, [])}); return
elseif islogical(values)
    values = uint8(values); values(missing) = 255; made = struct('kind', 'bool', 'cells', values); return
end
if ~isreal(values), error('nirs4all:Argument', '%s needs real numbers', name); end
if strncmp(name, 'target.', 7) && any(isinf(values)), error('nirs4all:Argument', 'y has an infinite value: write NaN for one that is not measured'); end
if ~measured && any(isinf(values)), error('nirs4all:Argument', '%s has an infinite value: write NaN for a missing one', name); end
whole = isinteger(values) || ~measured && all(isnan(values) | values == fix(values)); kinds = {'f64', 'int'};
made = struct('kind', kinds{whole + 1}, 'cells', full(double(values)));
end

function kind = kindOf(one)
if isempty(one) || isnumeric(one) && isscalar(one) && isnan(one), kind = '';
elseif ischar(one) && isrow(one) || isa(one, 'string'), kind = 'text';
elseif islogical(one) && isscalar(one), kind = 'bool';
elseif isnumeric(one) && isscalar(one) && ~(isinteger(one) && abs(double(one)) >= 2^53), kind = 'number';
else, kind = 'other'; end
end

% Texts, categories or dates.
function found = texts(values)
if ischar(values), found = cellstr(values); return; end
found = repmat({''}, size(values)); known = ~ismissing(values); found(known) = cellstr(values(known));
end
