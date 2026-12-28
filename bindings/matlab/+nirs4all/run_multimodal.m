function model = run_multimodal(data, pipeline, source_policies)
%RUN_MULTIMODAL Train on several sources with a policy for each of them.
%   nirs4all.run also reads several sources. This function is for sources that some samples do not have.
%   PIPELINE is a struct with steps and candidates, or its JSON text. For each source, SOURCEPOLICIES has
%   source_id, encoder ('identity', or 'ragged_summary' for series of different lengths) and missing_policy
%   ('reject' or 'zero_with_indicator'). The model is for nirs4all.predict, retrain and export.
if isstruct(source_policies), source_policies = num2cell(source_policies(:).'); end
model = nirs4all.internal.Model('multimodal', nirs4all.internal.call('run_multimodal', nirs4all.internal.ask('multimodal'), nirs4all.internal.object('dataset', nirs4all.internal.datasetText(data), ...
    'pipeline', nirs4all.internal.recipeText(pipeline), 'source_policies', nirs4all.internal.toJSON(source_policies))));
end
