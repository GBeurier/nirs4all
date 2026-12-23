fixture = getenv('NIRS4ALL_EXPERIMENT_FIXTURE');
assert(~isempty(fixture), 'Set NIRS4ALL_EXPERIMENT_FIXTURE to native-written experiment');
addpath(fileparts(fileparts(mfilename('fullpath'))));
view = nirs4all.resultView(fixture);
assert(strcmp(view.validation_level, 'native_results_and_model_prediction_closure'));
assert(~isempty(view.model_archive));
native = nirs4all.fromNativeJSON(native_results(fixture));
assert(isequaln(nirs4all.resultPredictions(view), native.predictions));
scores = nirs4all.resultCompare(view);
assert(isequaln(scores(1).metrics, native.score_set.reports(1).metrics));
rows = nirs4all.resultPredictions(view);
rows(1).y_pred(1) = 999;
assert(isequaln(nirs4all.resultPredictions(view), native.predictions));
failed = false;
try, nirs4all.resultPredictions(view, 'absent'); catch, failed = true; end
assert(failed);
mixedReports = jsondecode('[{"variant_id":"variant:one","partition":"validation"},{"partition":"final"}]');
mixedView = struct('score_set', struct('reports', {mixedReports}), ...
    'variant_ids', {{'variant:one'}}, 'winner_variant_id', 'variant:one');
compared = nirs4all.resultCompare(mixedView);
assert(iscell(compared) && numel(compared) == 2);
assert(compared{1}.is_winner && ~compared{2}.is_winner);
filtered = nirs4all.resultCompare(mixedView, 'variant:one', 'validation');
assert(iscell(filtered) && numel(filtered) == 1 && filtered{1}.is_winner);
% A report of no variant has a null variant_id, as in a search.
source = fullfile(fixture, 'results'); changed = tempname(); mkdir(changed);
cleanup = onCleanup(@() rmdir(changed, 's')); %#ok<NASGU>
scoreText = fileread(fullfile(source, 'score_set.json'));
manifestText = fileread(fullfile(source, 'manifest.json'));
manifest = nirs4all.fromNativeJSON(manifestText);
scoreText = regexprep(scoreText, '"variant_id":"[^"]*"', '"variant_id":null', 'once');
manifestText = strrep(manifestText, manifest.score_set_hash, hash('sha256', scoreText));
texts = {'score_set.json', scoreText; 'manifest.json', manifestText};
for k = 1:2
    fid = fopen(fullfile(changed, texts{k, 1}), 'w'); fwrite(fid, texts{k, 2}); fclose(fid);
end
copyfile(fullfile(source, 'predictions.parquet'), changed);
nirs4all.saveExperiment(changed, fullfile(changed, 'experiment'));
searched = nirs4all.resultView(fullfile(changed, 'experiment'));
assert(numel(nirs4all.resultCompare(searched)) == numel(scores));
assert(isequal(searched.variant_ids, view.variant_ids));
fprintf('Native Octave result view: PASS\n');
