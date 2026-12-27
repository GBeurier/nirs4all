function made = restoreRuntimes(workspace, request, destination)
%RESTORERUNTIMES Install again the runtimes that a workspace names.
made = nirs4all.command('runtime-restore', struct('workspace', workspace, 'destination', destination), request);
end
