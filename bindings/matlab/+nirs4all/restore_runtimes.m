function made = restore_runtimes(workspace, request, destination)
%RESTORE_RUNTIMES Install again the runtimes that a workspace names.
made = nirs4all.command('restore_runtimes', struct('workspace', workspace, 'destination', destination), request);
end
