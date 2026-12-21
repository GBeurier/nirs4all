% The native transport keeps ragged arrays, missing targets and singleton axes.
setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);

switch getenv('NIRS4ALL_RAGGED_ACTION')
    case 'fit'
        policies = jsondecode(fileread('policies.json'));
        model = nirs4all.runMultimodal(fileread('train.json'), ...
            fileread('pipeline.json'), policies, 'runId', 'run:octave');
        model.export('octave.json');
    case 'reopen'
        records = {fileread('predict.json'), fileread('predict-fresh.json')};
        labels = {'original', 'fresh'};
        models = struct();
        for producer = {'python', 'r', 'octave', 'node'}
            host = producer{1};
            model = nirs4all.NativeMultimodal.load(['selected-' host '.json']);
            models.(host) = model;
            for k = 1:numel(records)
                [~, raw] = model.predict(records{k}, 'runId', ...
                    ['run:octave:' host ':' labels{k}]);
                file = fopen(['octave-from-' host '-' labels{k} '.json'], 'wb');
                assert(file >= 0);
                fprintf(file, '%s', raw);
                assert(fclose(file) == 0);
            end
        end
        training = fileread('train.json');
        for producer = fieldnames(models)'
            host = producer{1};
            model = models.(host);
            retrained = model.retrain(training, ...
                'runId', ['run:retrain:octave:from:' host]);
            retrained.export(['retrained-octave-from-' host '.json']);
        end
        policies = jsondecode(fileread('policies.json'));
        cases = jsondecode(fileread('scope-cases.json'));
        for k = 1:numel(cases)
            model = nirs4all.runMultimodal(fileread(['scope-' cases{k} '.json']), ...
                fileread('scope-pipeline.json'), policies, 'runId', ['run:scope:octave:' cases{k}]);
            model.export(['scope-octave-' cases{k} '.json']);
            if strcmp(cases{k}, 'target_refit')
                model = nirs4all.NativeMultimodal.load('scope-octave-target_refit.json');
                [~, raw] = model.predict(records{2}, 'runId', 'run:octave:refit:fresh');
                file = fopen('refit-octave.json', 'wb');
                assert(file >= 0);
                fprintf(file, '%s', raw);
                assert(fclose(file) == 0);
            end
        end
        refusals = jsondecode(fileread('scope-refusals.json'));
        for k = 1:numel(refusals)
            name = refusals{k};
            try
                nirs4all.runMultimodal(fileread(['scope-' name '.json']), ...
                    fileread('scope-pipeline.json'), policies, 'runId', ['run:scope:octave:' name]);
            catch err
                file = fopen(['scope-octave-' name '.txt'], 'wb');
                fwrite(file, err.message);
                fclose(file);
                continue;
            end
            error('Accepted invalid origin for %s', name);
        end
    otherwise
        error('Expected NIRS4ALL_RAGGED_ACTION fit or reopen');
end
