classdef Workspace < handle
    % Read-only handle pinned to a verified Core workspace revision.
    properties (SetAccess = private)
        path
        workspaceId
        revision
        closed = false
    end
    properties (Access = private)
        cli
        children = {}
    end
    methods
        function obj = Workspace(path, cli)
            if nargin < 2, cli = ''; end
            obj.path = nirs4all.n4aAbsolutePath(path);
            obj.cli = nirs4all.nativeCli(cli);
            receipt = nirs4all.nativeWorkspace(obj.path, 'list', struct('verify_objects', true), ...
                'cli', obj.cli, 'readOnly', true);
            obj.workspaceId = receipt.workspace_id;
            obj.revision = receipt.revision;
            if isfield(receipt.result, 'unsupported')
                warning('nirs4all:workspace', ['The workspace holds entries of another version ' ...
                    'of nirs4all that cannot be read: %s'], jsonencode(receipt.result.unsupported));
            end
        end
        function value = runs(obj)
            catalog = obj.read('list', struct());
            value = catalog.runs;
        end
        function value = record(obj, profile, recordId)
            % Read one verified host record, or [] if the key is absent.
            value = obj.read('read_record', struct('profile', char(profile), 'record_id', char(recordId)));
        end
        function value = records(obj, profile, offset, limit)
            % Read verified host records, newest first, with a zero-based offset.
            if nargin < 3, offset = 0; end
            fields = struct('profile', char(profile), 'offset', offset);
            if nargin >= 4 && ~isempty(limit), fields.limit = limit; end
            value = obj.read('read_records', fields);
        end
        function value = predictions(obj, runId)
            view = obj.read('query', struct('run_id', char(runId)));
            value = nirs4all.predictionRows(view.predictions);
        end
        function value = scoreSummaries(obj, runId)
            % Read the owner-derived linked score summaries for this run.
            value = obj.read('query_score_summaries', struct('run_id', char(runId)));
        end
        function value = session(obj, runId)
            runs = obj.runs();
            if ~iscell(runs), runs = num2cell(runs); end
            if ~any(cellfun(@(run) strcmp(run.run_id, char(runId)), runs))
                error('nirs4all:workspace', 'Unknown workspace run');
            end
            value = nirs4all.WorkspaceSession(obj, runId);
            obj.children{end+1} = value;
        end
        function value = export(obj, destination)
            value = char(destination);
            obj.read('pack', struct('destination', nirs4all.n4aAbsolutePath(value)));
        end
        function close(obj)
            if ~obj.closed
                for index = 1:numel(obj.children), obj.children{index}.close(); end
                obj.children = {}; obj.closed = true;
            end
        end
        function delete(obj), obj.close(); end
        function requireOpen(obj)
            if obj.closed, error('nirs4all:workspace', 'Workspace is closed'); end
        end
    end
    methods (Hidden)
        function value = read(obj, operation, fields, methodsLibrary)
            obj.requireOpen();
            if nargin < 4, methodsLibrary = ''; end
            fields.expected_revision = obj.revision;
            fields.expected_workspace_id = obj.workspaceId;
            receipt = nirs4all.nativeWorkspace(obj.path, operation, fields, ...
                'cli', obj.cli, 'readOnly', true, 'methodsLibrary', methodsLibrary);
            if ~strcmp(receipt.workspace_id, obj.workspaceId) || receipt.revision ~= obj.revision
                error('nirs4all:workspace', 'Workspace identity or revision has changed');
            end
            value = receipt.result;
        end
    end
    methods (Static)
        function value = importSnapshot(archive, destination, cli)
            if nargin < 3, cli = ''; end
            cli = nirs4all.nativeCli(cli);
            destination = nirs4all.n4aAbsolutePath(destination);
            nirs4all.nativeWorkspace(destination, 'unpack', ...
                struct('archive', nirs4all.n4aAbsolutePath(archive)), 'cli', cli);
            value = nirs4all.Workspace(destination, cli);
        end
    end
end
