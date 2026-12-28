setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
% The native transport keeps ragged arrays, missing targets and singleton axes.
library = getenv('N4M_LIBRARY_PATH'); read = @(name) strtrim(fileread(name));
ask = @(command, run_id, record) nirs4all.command(command, struct('methods_library', library, 'run_id', run_id), record);
fit = @(data, pipeline, run_id) ask('run_multimodal', run_id, sprintf('{"dataset":%s,"pipeline":%s,"source_policies":%s}', read(data), read(pipeline), read('policies.json')));
write = @(name, value) nirs4all.internal.writeBytes(name, uint8(nirs4all.native_json(value)));
switch getenv('NIRS4ALL_RAGGED_ACTION')
    case 'fit'
        write('octave.json', fit('train.json', 'pipeline.json', 'run:octave'));
    case 'reopen'
        predict = @(model, data, run_id) ask('native-multimodal-predict', run_id, sprintf('{"model":%s,"dataset":%s}', read(model), read(data)));
        for producer = {'python', 'r', 'octave', 'node'}
            host = producer{1}; model = ['selected-' host '.json'];
            write(['octave-from-' host '-original.json'], predict(model, 'predict.json', ['run:octave:' host ':original']));
            write(['octave-from-' host '-fresh.json'], predict(model, 'predict-fresh.json', ['run:octave:' host ':fresh']));
            write(['retrained-octave-from-' host '.json'], ask('native-multimodal-retrain', ['run:retrain:octave:from:' host], ...
                sprintf('{"model":%s,"dataset":%s}', read(model), read('train.json'))));
        end
        for item = jsondecode(read('scope-cases.json')).'
            write(['scope-octave-' item{1} '.json'], fit(['scope-' item{1} '.json'], 'scope-pipeline.json', ['run:scope:octave:' item{1}]));
            if strcmp(item{1}, 'target_refit')
                write('refit-octave.json', predict('scope-octave-target_refit.json', 'predict-fresh.json', 'run:octave:refit:fresh'));
            end
        end
        for item = jsondecode(read('scope-refusals.json')).'
            refusal = '';
            try, fit(['scope-' item{1} '.json'], 'scope-pipeline.json', ['run:scope:octave:' item{1}]); catch err, refusal = err.message; end
            if isempty(refusal), error('Accepted invalid origin for %s', item{1}); end
            file = fopen(['scope-octave-' item{1} '.txt'], 'wb'); fwrite(file, refusal); fclose(file);
        end
    otherwise
        error('Expected NIRS4ALL_RAGGED_ACTION fit or reopen');
end
