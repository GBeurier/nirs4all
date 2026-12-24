function workflow = loadWorkflow(directory, cli)
%LOADWORKFLOW Reopen an archive with native-validated outcome/configuration.
if nargin<2, cli=''; end
metadata=nirs4all.fromNativeJSON(fileread(fullfile(directory,'workflow.json')));
if ~strcmp(metadata.schema,'nirs4all.workflow.v1') || ...
        (isfield(metadata,'archive') && ~strcmp(metadata.archive,'model.n4a'))
    error('nirs4all:WorkflowExport','Invalid workflow metadata');
end
archive=fullfile(directory,'model.n4a');
if ~exist(archive,'file'), error('nirs4all:WorkflowExport','Missing native archive'); end
[native, nativeJson, cli]=nirs4all.workflowCli(cli,'workflow-load',[],struct('archive',archive));
c=metadata.config;
if isfield(c,'sourceId'), c.source_id=c.sourceId; end   % written by Octave up to release 0.10
if ~isfield(metadata,'training_outcome_fingerprint')
    error('nirs4all:WorkflowExport','Missing native training identity');
end
fingerprint=metadata.training_outcome_fingerprint;
if ~strcmp(native.training_outcome.outcome_fingerprint,fingerprint) || ...
        ~strcmp(native.config.source_id,c.source_id) || ~strcmp(native.config.preprocessing,c.preprocessing) || ...
        ~isequal(native.config.components(:),c.components(:))
    error('nirs4all:WorkflowExport','Workflow metadata differs from native archive');
end
workflow=struct('schema','nirs4all.workflow.v1','archive',native.model_archive,'outcome',native,'cli',cli,'native_json',nativeJson, ...
    'config',struct('sourceId',native.config.source_id,'components',native.config.components, ...
                    'preprocessing',native.config.preprocessing));
end
