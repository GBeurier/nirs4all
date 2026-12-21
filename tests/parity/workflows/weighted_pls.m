addpath(getenv('NIRS4ALL_MATLAB'));
dataset = fileread('data.json');
recipe = jsondecode(fileread('recipe.json'));
query = jsondecode(fileread('query.json'));
for item = {'operands', 'zero-role', 'origin-fallback'}
    name = item{1};
    stem = 'octave';
    if ~strcmp(name, 'operands')
        stem = [stem '-' name];
    end
    path = [stem '-model.json'];
    operands = jsondecode(fileread([name '.json']));
    fitted = nirs4all.runPipeline(dataset, recipe, 'operands', operands);
    fitted.export(path);
    loaded = nirs4all.NativePipeline.load(path);
    [~, receipt] = loaded.predict(query.x, 'sampleIds', query.sample_ids);
    file = fopen([stem '-replay.json'], 'w');
    fprintf(file, '%s', receipt);
    fclose(file);
end
for item = {'missing', 'negative'}
    name = item{1};
    operands = jsondecode(fileread([name '.json']));
    refusal = '';
    try
        nirs4all.runPipeline(dataset, recipe, 'operands', operands);
    catch error
        refusal = error.message;
    end
    assert(~isempty(refusal), ['Octave accepted the ' name ' weight case']);
    file = fopen(['octave-' name '-refusal.txt'], 'w');
    fprintf(file, '%s', refusal);
    fclose(file);
end
