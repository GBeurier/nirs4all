addpath(getenv('NIRS4ALL_MATLAB'));
query = jsondecode(fileread('query.json'));
nirs4all.export(nirs4all.run('stack.json', 'data.json', 'saveArtifacts', false), 'octave-model.json');
replay = nirs4all.predict(nirs4all.loadModel('octave-model.json'), query.x, 'sampleIds', query.sample_ids);
file = fopen('octave-replay.json', 'w'); fprintf(file, '%s', nirs4all.nativeJSON(replay)); fclose(file);
