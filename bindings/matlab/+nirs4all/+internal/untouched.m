function text = untouched(value)
%UNTOUCHED The exact JSON text of a result of Core.
if ~isstruct(value) || ~isfield(value, 'native_json')
    error('nirs4all:Argument', 'Give the untouched result of the function that made it');
end
text = value.native_json;
end
