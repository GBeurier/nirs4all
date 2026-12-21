function [response, nativeJson] = nativeWorkspace(path, operation, fields, varargin)
%NATIVEWORKSPACE Access a local Core project with no Python runtime.
% The second output preserves original JSON shapes and integer fingerprints.
% Pass a scalar struct without name, or exact JSON with a matching name.
% Set fields.expected_revision and fields.expected_workspace_id to pin a read.
if nargin < 3, fields = struct(); end
p = inputParser;
addParameter(p, 'cli', '');
addParameter(p, 'readOnly', false, @(x) islogical(x) && isscalar(x));
addParameter(p, 'methodsLibrary', '');
parse(p, varargin{:});
if isstruct(fields) && isscalar(fields) && ~isfield(fields, 'name')
    fields.name = char(operation);
    request = struct('schema', 'nirs4all.native-workspace.v1', ...
        'read_only', p.Results.readOnly, 'operation', fields);
    for field = {'expected_revision', 'expected_workspace_id'}
        name = field{1};
        if isfield(fields, name)
            request.(name) = fields.(name);
            request.operation = rmfield(request.operation, name);
        end
    end
elseif (ischar(fields) && isrow(fields)) || (isstring(fields) && isscalar(fields))
    text = char(fields);
    trimmed = strtrim(text);
    if isempty(trimmed) || trimmed(1) ~= '{' || trimmed(end) ~= '}'
        error('nirs4all:WorkspaceRequest', 'Expected a JSON operation object');
    end
    decoded = jsondecode(text);
    if ~isstruct(decoded) || ~isscalar(decoded) || ~isfield(decoded, 'name') || ...
            ~ischar(decoded.name) || ~strcmp(decoded.name, char(operation))
        error('nirs4all:WorkspaceRequest', 'JSON operation name must match the requested operation');
    end
    % Decode only to check the name. Let Core validate the original operation.
    request = ['{"schema":"nirs4all.native-workspace.v1","read_only":' ...
        jsonencode(p.Results.readOnly) ',"operation":' text '}'];
else
    error('nirs4all:WorkspaceRequest', 'Expected operation fields without name');
end
flags = struct('workspace', char(path));
if ~isempty(p.Results.methodsLibrary), flags.methods_library = p.Results.methodsLibrary; end
[response, nativeJson] = nirs4all.workflowCli(p.Results.cli, 'workspace', request, flags);
end
