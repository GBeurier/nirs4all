function answer = isPath(value)
%ISPATH Whether VALUE is one line of text that is no JSON.
if isstring(value) && isscalar(value), value = char(value); end
answer = ischar(value) && size(value, 1) == 1 && isempty(regexp(value, '^\s*[\[{]', 'once'));
end
