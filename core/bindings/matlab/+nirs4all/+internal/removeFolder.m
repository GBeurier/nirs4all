function removeFolder(path)
%REMOVEFOLDER Remove a folder with its files, without a question to the user.
if exist('OCTAVE_VERSION', 'builtin') == 5, confirm_recursive_rmdir(false, 'local'); end
rmdir(path, 's');
end
