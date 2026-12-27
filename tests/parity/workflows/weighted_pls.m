addpath(getenv('NIRS4ALL_MATLAB'));
query = jsondecode(fileread('query.json'));
train = @(name) nirs4all.run('recipe.json', nirs4all.dataset(fileread('data.json'), [], 'operands', jsondecode(fileread([name '.json']))), 'saveArtifacts', false);
for item = {'operands', 'zero-role', 'origin-fallback'}
    stem = 'octave'; if ~strcmp(item{1}, 'operands'), stem = [stem '-' item{1}]; end
    nirs4all.export(train(item{1}), [stem '-model.json']);
    replay = nirs4all.predict(nirs4all.loadModel([stem '-model.json']), query.x, 'sampleIds', query.sample_ids);
    file = fopen([stem '-replay.json'], 'w'); fprintf(file, '%s', nirs4all.nativeJSON(replay)); fclose(file);
end
for item = {'missing', 'negative'}
    refusal = '';
    try, train(item{1}); catch err, refusal = err.message; end
    assert(~isempty(refusal), ['Octave accepted the ' item{1} ' weight case']);
    file = fopen(['octave-' item{1} '-refusal.txt'], 'w'); fprintf(file, '%s', refusal); fclose(file);
end
