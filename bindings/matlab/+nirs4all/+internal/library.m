function path = library(needed)
%LIBRARY The library of nirs4all-methods, from N4M_LIBRARY_PATH or N4M_LIB_PATH.
path = getenv('N4M_LIBRARY_PATH'); if isempty(path), path = getenv('N4M_LIB_PATH'); end
if isempty(path) && (nargin < 1 || needed)
    error('nirs4all:Core', 'Set N4M_LIBRARY_PATH to the library of nirs4all-methods, libn4m');
end
end
