classdef WorkspaceSession < handle
    % Fitted Methods replay pinned to the parent Core workspace revision.
    properties (SetAccess = private)
        closed = false
    end
    properties (Access = private)
        workspace
        runId
    end
    methods
        function obj = WorkspaceSession(workspace, runId)
            workspace.requireOpen(); obj.workspace = workspace; obj.runId = char(runId);
        end
        function value = predict(obj, X, sampleIds)
            if obj.closed, error('nirs4all:workspace', 'Workspace session is closed'); end
            obj.workspace.requireOpen();
            if isstring(sampleIds), sampleIds = cellstr(sampleIds); end
            if ~iscellstr(sampleIds) || ~isvector(sampleIds) || ~isnumeric(X) || ~ismatrix(X) || ...
                    ~isreal(X) || size(X,1) ~= numel(sampleIds)
                error('nirs4all:workspace', 'X must be a real numeric matrix with explicit sample IDs');
            end
            library = getenv('N4M_LIBRARY_PATH');
            if isempty(library)
                error('nirs4all:workspace', 'Set N4M_LIBRARY_PATH for fitted Methods replay');
            end
            rows = arrayfun(@(index) num2cell(X(index,:)), 1:size(X,1), 'UniformOutput', false);
            request = struct('run_id', obj.runId, 'x', {rows}, 'sample_ids', {reshape(sampleIds, 1, [])});
            value = obj.workspace.read('predict_matrix', request, nirs4all.n4aAbsolutePath(library));
            if ~isequal(value.sample_ids(:), sampleIds(:))
                error('nirs4all:workspace', 'Returned sample IDs do not match the request');
            end
            value.sample_ids = reshape(value.sample_ids, size(sampleIds));
        end
        function close(obj), obj.closed = true; end
        function delete(obj), obj.close(); end
    end
end
