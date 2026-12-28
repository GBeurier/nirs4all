addpath(getenv('NIRS4ALL_MATLAB'));
query = jsondecode(fileread('query.json'));
nirs4all.export(nirs4all.run('stack.json', 'data.json', 'save_artifacts', false), 'octave-model.json');
replay = nirs4all.predict(nirs4all.load_model('octave-model.json'), query.x, 'sample_ids', query.sample_ids);
file = fopen('octave-replay.json', 'w'); fprintf(file, '%s', nirs4all.native_json(replay)); fclose(file);
