function made = prepare_python_runtime(lock, destination, python, uv, wheelhouse, restore_inventory_sha256)
%PREPARE_PYTHON_RUNTIME Install a locked Python in a new folder, without the network.
if nargin < 6, restore_inventory_sha256 = ''; end
made = nirs4all.command('prepare_python_runtime', struct('destination', destination, 'python', python, 'uv', uv, 'wheelhouse', wheelhouse, ...
    'restore_inventory_sha256', restore_inventory_sha256), lock);
end
