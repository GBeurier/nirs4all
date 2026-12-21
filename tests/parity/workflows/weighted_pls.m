addpath(getenv('NIRS4ALL_MATLAB'));
dataset = fileread('data.json');
recipe = jsondecode(fileread('recipe.json'));
query = jsondecode(fileread('query.json'));
fitted = nirs4all.runPipeline(dataset, recipe, 'operands', jsondecode(fileread('operands.json')));
fitted.export('octave-model.json');
loaded = nirs4all.NativePipeline.load('octave-model.json');
[~, receipt] = loaded.predict(query.x, 'sampleIds', query.sample_ids);
file = fopen('octave-replay.json', 'w');
fprintf(file, '%s', receipt);
fclose(file);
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
