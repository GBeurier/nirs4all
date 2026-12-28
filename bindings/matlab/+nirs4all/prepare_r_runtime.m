function made = prepare_r_runtime(lock, destination, bundle, restore_inventory_sha256)
%PREPARE_R_RUNTIME Install a locked R library in a new folder, without the network.
if nargin < 4, restore_inventory_sha256 = ''; end
made = nirs4all.command('prepare_r_runtime', struct('destination', destination, 'bundle', bundle, ...
    'restore_inventory_sha256', restore_inventory_sha256), lock);
end
