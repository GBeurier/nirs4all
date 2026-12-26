% Structured SDK requests, including singleton arrays and full-width IDs.
root = fileparts(fileparts(mfilename('fullpath'))); addpath(root);
dataset = fileread(fullfile(root,'tests','fixtures','workflow_dense.json'));
data = jsondecode(dataset).dataset;
ids = cellstr(data.sample_ids).';
step.method_id = 'models.regularized.weighted_pls';
step.role = 'regressor';
step.params = struct('n_components', 2);
step.fit_inputs.sample_weight.metadata = 'weight';
recipe = struct('steps', step, 'candidates', struct());
for i = numel(ids):-1:1
    operands.metadata.weight.(ids{i}) = i;
end
model = nirs4all.runPipeline(dataset, recipe, 'operands', operands);
kept = [tempname() '.jsonl'];
for attempt = 1:2   % the second call takes its folds from the file
    same = nirs4all.runPipeline(dataset, recipe, 'operands', operands, 'nJobs', 2, 'checkpoint', kept);
    assert(isequal(same.outcome.score_set, model.outcome.score_set));
end
delete(kept);
X = data.sources(1).array.values;
[~, out] = model.predict(X(1,:), 'sampleIds', ids(1));
assert(strcmp(jsondecode(out).outputs(1).predictions(1).sample_ids{1}, ids{1}));
fresh = model.retrain(dataset, "operands", operands);
again = fresh.predict(X(1,:), "sampleIds", ids(1));
first = nirs4all.fromNativeJSON(out);   % jsondecode of Octave changes the last digit
assert(isequal(again.outputs(1).predictions.values, first.outputs(1).predictions.values));
operands.metadata.weight = rmfield(operands.metadata.weight,ids{1});
% The data has 7 bands: 8 components cannot be fitted, and the other choice is the model.
pls = struct('method_id', 'models.pls.pls_regression', 'role', 'regressor');
lastwarn('');
best = nirs4all.runPipeline(dataset, struct('steps', pls, 'candidates', struct('n_components', {2, 8})));
assert(~isempty(strfind(lastwarn(), '1 of 2 variants failed')));
assert(numel(best.outcome.score_set.failed_variants) == 1);
refused = false;
try
    nirs4all.runPipeline(dataset, recipe, 'operands', operands);
catch err
    refused = ~isempty(strfind(err.message, 'missing requested operand'));
end
assert(refused);
assert(strcmp(nirs4all.nativeJSON(intmax('uint64')), '18446744073709551615'));
assert(strcmp(nirs4all.nativeJSON({{1},{2}}), '[[1],[2]]'));
op.method_id = 'diagnostics.permdisp';
op.params.n_permutations = 2;
op.groups.sample_ids = fliplr(ids);
op.groups.values = mod(numel(ids):-1:1,2);
op.draws.node_id = 'chart:procedure';
op.draws.phase = 'REFIT';
op.draws.sample_ids = ids;
op.draws.candidate = op.params;
op.draws.records = [0:11;11:-1:0];
chart = nirs4all.runProcedureCharts([], [], X, ids, 'operation', op);
assert(~isempty(jsondecode(chart.record_json).procedure_results.outputs));
op.draws.sample_ids = fliplr(ids);
refused = false;
try
    nirs4all.runProcedureCharts([], [], X, ids, 'operation', op);
catch err
    refused = ~isempty(strfind(err.message, 'recorded draws'));
end
assert(refused);
