function [path, cleanup] = temporary(bytes)
%TEMPORARY A .n4a file with these bytes, until CLEANUP goes.
path = [tempname() '.n4a']; cleanup = onCleanup(@() remove(path));
if nargin, nirs4all.internal.writeBytes(path, bytes); end
end

function remove(path)
if exist(path, 'file') == 2, delete(path); end
end
