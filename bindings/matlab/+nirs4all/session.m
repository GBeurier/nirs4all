function made = session(pipeline, varargin)
%SESSION A recipe with its options and its last model.
%   The options are those of nirs4all.run. session.run(dataset) trains the recipe, and session.model is the
%   last model: nirs4all.predict(session, X) and the other functions use it.
if nargin < 1, pipeline = []; end
made = nirs4all.internal.Session(pipeline, varargin);
end
