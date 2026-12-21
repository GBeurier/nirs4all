addpath(getenv('NIRS4ALL_MATLAB'));
query = jsondecode(fileread('query.json'));
fitted = nirs4all.runPipeline(fileread('data.json'), fileread('stack.json'));
fitted.export('octave-model.json');
loaded = nirs4all.NativePipeline.load('octave-model.json');
[~, receipt] = loaded.predict(query.x, 'sampleIds', query.sample_ids);
file = fopen('octave-replay.json', 'w');
fprintf(file, '%s', receipt);
fclose(file);
