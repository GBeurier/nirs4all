function made = made(command, record, options)
%MADE The results that a command of Core writes in a temporary folder.
if nargin < 3, options = struct(); end
kept = nirs4all.internal.Folder(); options.destination = kept.at('results');
nirs4all.internal.call(command, options, record);
made = nirs4all.internal.Results({options.destination}, {kept});
end
