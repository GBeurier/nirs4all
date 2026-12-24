function directory = exportWorkflow(workflow, directory)
%EXPORTWORKFLOW Copy the shared archive with path-free native identity metadata.
%   Python and R write the same workflow.json, so each host loads the folder.
c=workflow.config;
metadata=struct('schema','nirs4all.workflow.v1', ...
    'config',struct('source_id',c.sourceId,'components',c.components(:).','preprocessing',c.preprocessing), ...
    'training_outcome_fingerprint',workflow.outcome.training_outcome.outcome_fingerprint);
cli = ''; if isfield(workflow,'cli'), cli = workflow.cli; end
directory = nirs4all.exportBundle(workflow.archive, directory, metadata, 'workflow.json', cli);
end
