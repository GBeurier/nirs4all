function [result, nativeJson] = roleOperation(operation, request, varargin)
%ROLEOPERATION Fit one authorized training view or apply a cold V8 model.
%   REQUEST is exact JSON text or a struct. In a struct, x, y and
%   target_domain.values are numeric matrices with one row per sample; NaN in x
%   marks a missing value. FITTED is the JSON text returned in NATIVEJSON by
%   'fit', or the decoded fitted model of a result.
p = inputParser();
addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH'));
addParameter(p, 'cli', '');
parse(p, varargin{:});
if ~any(strcmp(operation, {'fit','apply'}))
    error('nirs4all:RoleOperation', 'Expected fit or apply');
end
if isstruct(request), request = requestText(request); end
[result, nativeJson] = nirs4all.workflowCli(p.Results.cli, ['role-' operation], ...
    request, struct('methods_library', p.Results.methodsLibrary));
end

function text = requestText(request)
for key = {'x', 'y'}
    if isfield(request, key{1}) && isnumeric(request.(key{1}))
        request.(key{1}) = nirs4all.matrixRows(request.(key{1}));
    end
end
if isfield(request, 'target_domain') && isnumeric(request.target_domain.values)
    request.target_domain.values = nirs4all.matrixRows(request.target_domain.values);
end
fitted = '';
if isfield(request, 'fitted') && ischar(request.fitted)
    fitted = [',"fitted":' request.fitted]; request = rmfield(request, 'fitted');
elseif isfield(request, 'fitted') && isstruct(request.fitted)
    % Decoding collapses one-element arrays.
    request.fitted.states = asList(request.fitted.states);
    request.fitted.recipe.pipeline = asList(request.fitted.recipe.pipeline);
end
text = nirs4all.nativeJSON(request, true);
text = [text(1:end-1) fitted '}'];
if strncmp(text, '{,', 2), text(2) = []; end
end

function value = asList(value)
if ~iscell(value), value = num2cell(value); end
end
