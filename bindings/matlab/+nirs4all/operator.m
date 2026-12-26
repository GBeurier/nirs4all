function step = operator(name, varargin)
%OPERATOR A step of a recipe: the name of a method and its parameters.
%   NAME has a language before it: 'n4m:preprocessing.scatter.snv' for a method of nirs4all-methods,
%   'python:sklearn.linear_model.Ridge', 'r:ranger::ranger' or 'octave:mymodel'. Without a language it is a
%   function of Octave: see nirs4all.controller. The parameters are pairs of a name and a value.
%   A model stands under model: struct('model', nirs4all.operator('mymodel', 'alpha', 0.5)).
if isempty(regexp(name, '^[a-z0-9]+:[^:]', 'once')), name = ['octave:' name]; end
if mod(numel(varargin), 2), error('nirs4all:Argument', 'Give the parameters in pairs: a name and a value'); end
params = struct();
for i = 1:2:numel(varargin), params.(varargin{i}) = varargin{i + 1}; end
step = struct('class', name, 'params', params);
end
