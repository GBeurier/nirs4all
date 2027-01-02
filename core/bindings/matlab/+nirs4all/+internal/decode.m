function value = decode(text)
%DECODE A JSON record of Core. Octave keeps its names as they are, and MATLAB makes them names of fields.
if exist('OCTAVE_VERSION', 'builtin') == 5, value = nirs4all.internal.fromJSON(text, 'makeValidName', false);
else, value = nirs4all.internal.fromJSON(text); end
value = nirs4all.internal.numbers(value);
end
