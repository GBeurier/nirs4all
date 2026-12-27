function made = preparePythonRuntime(lock, destination, python, uv, wheelhouse, restoreInventorySha256)
%PREPAREPYTHONRUNTIME Install a locked Python in a new folder, without the network.
if nargin < 6, restoreInventorySha256 = ''; end
made = nirs4all.command('runtime-prepare-python', struct('destination', destination, 'python', python, 'uv', uv, 'wheelhouse', wheelhouse, ...
    'restoreInventorySha256', restoreInventorySha256), lock);
end
