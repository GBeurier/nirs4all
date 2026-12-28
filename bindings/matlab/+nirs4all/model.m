function made = model(object, row)
%MODEL The model of one row of the results.
%   OBJECT is the result of nirs4all.run, a session, an experiment or a workspace. ROW is a row of nirs4all.results, or a run
%   id. By default it is the best model; a workspace needs it.
if nargin < 2, row = struct(); end
if ischar(row), row = struct('run_id', row); end
row = rmfield(row, setdiff(fieldnames(row), {'run_id', 'variant_id', 'model_id', 'model_name', 'fold_id'}));
if isstruct(object) && isfield(object, 'kind') && strcmp(object.kind, 'workspace')
    if ~isfield(row, 'run_id'), error('nirs4all:Argument', 'Name the run of the workspace'); end
    [path, cleanup] = nirs4all.internal.temporary(); %#ok<ASGLU>
    nirs4all.workspace(object, 'export_model', 'run_id', row.run_id, 'row', row, 'destination', path, 'read_only', true);
    made = nirs4all.load_model(path);
    return
end
if isstruct(object) && isfield(object, 'kind') && strcmp(object.kind, 'experiment'), object = object.path; end
object = nirs4all.internal.asModel(object);
place = '';
if ~isempty(fieldnames(row)), place = nirs4all.internal.toJSON(row); end
made = nirs4all.internal.Model('run', nirs4all.internal.call('model', struct(), nirs4all.internal.object('model', object.native_json, 'row', place)));
end
