function made = model(object, row)
%MODEL The model of one row of the results.
%   OBJECT is the result of nirs4all.run, a session or a workspace. ROW is a row of nirs4all.results, or a run
%   id. By default it is the best model; a workspace needs it.
if nargin < 2, row = struct(); end
if ischar(row), row = struct('run_id', row); end
if isstruct(object) && isfield(object, 'kind') && strcmp(object.kind, 'workspace')
    if ~isfield(row, 'run_id'), error('nirs4all:Argument', 'Name the run of the workspace'); end
    [path, cleanup] = nirs4all.internal.temporary(); %#ok<ASGLU>
    nirs4all.workspace(object, 'export_model', 'runId', row.run_id, 'destination', path, 'readOnly', true);
    made = nirs4all.loadModel(path);
    return
end
if isa(object, 'nirs4all.internal.Session'), object = object.model; end
if ~isa(object, 'nirs4all.internal.Model'), error('nirs4all:Argument', 'model reads the result of nirs4all.run'); end
row = rmfield(row, setdiff(fieldnames(row), {'run_id', 'variant_id', 'model_id', 'model_name', 'fold_id'})); place = '';
if ~isempty(fieldnames(row)), place = nirs4all.internal.toJSON(row); end
made = nirs4all.internal.Model('run', nirs4all.internal.call('pipeline-model', struct(), nirs4all.internal.object('model', object.native_json, 'row', place)));
end
