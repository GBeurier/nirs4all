function text = native_json(object)
%NATIVE_JSON The exact JSON that Core wrote for a result.
%   A result is a struct. It cannot keep every distinction of JSON: a list of one number and a number, a null
%   in a list of numbers (NaN), or an integer above 2^53. This text can go to another language.
if ~(isa(object, 'nirs4all.internal.Model') || isstruct(object) && isfield(object, 'native_json'))
    error('nirs4all:Argument', 'This object holds no JSON of Core');
end
text = object.native_json;
end
