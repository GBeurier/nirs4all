function path = methodsLibrary(path)
%METHODSLIBRARY Library of Methods: PATH, or N4M_LIBRARY_PATH, or N4M_LIB_PATH.
if isempty(path), path = getenv('N4M_LIBRARY_PATH'); end
if isempty(path), path = getenv('N4M_LIB_PATH'); end
end
