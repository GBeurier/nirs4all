function made = prepareRRuntime(lock, destination, bundle, restoreInventorySha256)
%PREPARERRUNTIME Install a locked R library in a new folder, without the network.
if nargin < 4, restoreInventorySha256 = ''; end
made = nirs4all.command('runtime-prepare-r', struct('destination', destination, 'bundle', bundle, ...
    'restoreInventorySha256', restoreInventorySha256), lock);
end
