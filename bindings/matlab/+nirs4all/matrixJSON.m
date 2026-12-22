function text = matrixJSON(value)
%MATRIXJSON Encode a real matrix as a JSON array of rows, without rounding.
%   A one-row or one-column matrix keeps both dimensions: [1;2] becomes
%   [[1],[2]]. Doubles use 17 significant digits, integer classes every digit.
%   NaN becomes null; callers that need finite data check it first.
if ~isnumeric(value) || ~isreal(value) || ~ismatrix(value) || any(isinf(value(:)))
    error('nirs4all:NativeJSON', 'Expected a real matrix without infinite values');
end
[rows, cols] = size(value);
if isempty(value), text = ['[' strjoin(repmat({'[]'}, 1, rows), ',') ']']; return; end
value = full(value);
if isa(value, 'uint64'), number = '%u,'; elseif isinteger(value), number = '%d,'; else, number = '%.17g,'; end
text = sprintf(number, value.');
if any(isnan(value(:))), text = strrep(text, 'NaN', 'null'); end
commas = find(text == ',');
text(commas(cols:cols:end)) = ';';   % row ends
text = ['[[' strrep(text(1:end-1), ';', '],[') ']]'];
end
