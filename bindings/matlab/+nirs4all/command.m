function [answer, text] = command(name, options, record)
%COMMAND Run a command of Core.
%   The other functions of this package call the program of Core for you. This one gives you its other
%   commands: disp(nirs4all.command('help')) lists them.
%   OPTIONS is a struct: struct('runId', 'a') is --run-id a. RECORD is what the command reads in --input:
%   a value, or JSON text. ANSWER is a struct, or text when it is no JSON. TEXT is its exact text.
if nargin < 2, options = struct(); end
if nargin < 3, record = ''; end
if ~ischar(record), record = nirs4all.internal.toJSON(record, true); end
[answer, text] = nirs4all.internal.call(name, nirs4all.internal.snake(options), record);
end
