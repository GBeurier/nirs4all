function [result, nativeJson] = openWorkspaceExperiment(path, runId, varargin)
%OPENWORKSPACEEXPERIMENT Read a closed experiment in a live Core workspace.
%   Pass 'expectedRevision' to require the revision returned by a prior read.
%   The second output preserves the exact receipt, including wide integers.
p = inputParser;
addParameter(p, 'cli', '');
addParameter(p, 'expectedRevision', []);
parse(p, varargin{:});
fields = struct('run_id', char(runId));
if ~isempty(p.Results.expectedRevision)
    fields.expected_revision = p.Results.expectedRevision;
end
[receipt, nativeJson] = nirs4all.nativeWorkspace(path, 'query', fields, ...
    'cli', p.Results.cli, 'readOnly', true);
view = receipt.result;
if ~isstruct(view) || ~all(isfield(view, {'manifest', 'score_set', 'predictions'})) || ...
        ~isfield(view.manifest, 'selected_variant_id') || ~isfield(view.score_set, 'reports')
    error('nirs4all:WorkspaceExperiment', 'Workspace run is not a closed experiment');
end
if ~isfield(view.manifest, 'run_id') || ~strcmp(view.manifest.run_id, fields.run_id)
    error('nirs4all:WorkspaceExperiment', 'Workspace experiment run identity does not match the query');
end
rows = nirs4all.predictionRows(view.predictions);
reports = view.score_set.reports;
variants = arrayfun(@(row) row.variant_id, rows(:), 'UniformOutput', false);
for k = 1:numel(reports)
    if iscell(reports), report = reports{k}; else, report = reports(k); end
    if isfield(report, 'variant_id'), variants{end+1, 1} = report.variant_id; end %#ok<AGROW>
end
winner = view.manifest.selected_variant_id;
if ~any(strcmp(variants, winner))
    error('nirs4all:WorkspaceExperiment', 'Winner is absent from native results');
end
result = struct('run_id', fields.run_id, 'winner_variant_id', winner, ...
    'workspace_id', receipt.workspace_id, 'workspace_revision', receipt.revision, ...
    'variant_ids', {unique(variants)}, 'score_set', view.score_set, 'predictions', rows, ...
    'view', view, 'model_archive', '', 'validation_level', 'core_workspace_projection', ...
    'unattested_display_fields', {{'dataset', 'task_type'}});
end
