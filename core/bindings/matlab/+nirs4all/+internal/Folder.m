classdef Folder < handle
    %FOLDER A temporary folder. It goes with the last object that holds it.
    properties (SetAccess = private)
        path
    end
    methods
        function self = Folder()
            self.path = tempname(); mkdir(self.path);
        end
        function path = at(self, name)
            %AT The path of a file or of a folder inside.
            path = fullfile(self.path, name);
        end
        function delete(self)
            if exist(self.path, 'dir') == 7, nirs4all.internal.removeFolder(self.path); end
        end
    end
end
