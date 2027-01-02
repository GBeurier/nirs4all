function path = export(model, path, varargin)
%EXPORT Write a model to a .n4a file, which every language reads.
%   MODEL is the result of nirs4all.run, one of its models, a session, or the path of a file. A PATH without a
%   suffix gets .n4a. By default the file holds no data of the laboratory. contents says what goes in it:
%   'results' adds the scores and the predictions, 'all' each part, a cell array names the parts, and a struct
%   gives them with their options, as struct('model', true, 'documents', {{'protocol.pdf'}}).
%
%   Example:
%     nirs4all.export(result.best, 'protein.n4a', 'contents', 'results');
o = nirs4all.internal.given({'contents'}, varargin); contents = '';
if isfield(o, 'contents'), contents = nirs4all.internal.toJSON(o.contents); end
model = nirs4all.internal.asModel(model); [options, kept] = model.place(); %#ok<ASGLU>
options.destination = nirs4all.internal.fullPath(path);
made = nirs4all.internal.warn(nirs4all.internal.call('export', options, nirs4all.internal.object('contents', contents)));
path = made.path;
end
