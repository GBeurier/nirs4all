setenv('PATH', getenv('WORKSPACE_TEST_PATH'));
addpath(getenv('NIRS4ALL_MATLAB'));
assert(system('command -v python || command -v python3') ~= 0);
fixture = jsondecode(fileread('fixture.json'));
nirs4all.nativeWorkspace('octave-project', 'create', struct('project_id', 'standalone'));
append = fileread('append.json');
refusals = {
    'list', append, false, 'JSON operation name must match';
    'append_prediction', append, true, 'read_only';
    'list', '{"name":"read_prediction","name":"list"}', true, 'duplicate field';
    'list', '{"name":"list","methods_library":"/unexpected"}', true, 'unknown field';
    'list', '{"name":"list"},"expected_revision":0,"extra":{}', true, ''
};
for i = 1:size(refusals, 1)
    refused = false;
    try
        nirs4all.nativeWorkspace('octave-project', refusals{i, 1}, refusals{i, 2}, ...
            'readOnly', refusals{i, 3});
    catch failure
        refused = isempty(refusals{i, 4}) || ...
            ~isempty(strfind(failure.message, refusals{i, 4}));
        if ~refused, rethrow(failure); end
    end
    assert(refused);
end
before = nirs4all.nativeWorkspace('octave-project', 'list', struct(), 'readOnly', true);
assert(before.revision == 0);
nirs4all.nativeWorkspace('octave-project', 'append_prediction', append);
[written, raw] = nirs4all.nativeWorkspace('octave-project', 'read_prediction', ...
    jsonencode(struct('name', 'read_prediction', 'prediction_id', fixture.prediction_id)), ...
    'readOnly', true);
assert(isequal(written.result.prediction.sample_labels, fixture.prediction.sample_labels));
% Keep native JSON so singleton matrix dimensions and signed zeros survive.
file = fopen('octave-write.json', 'w');
fprintf(file, '%s', raw);
fclose(file);

for operation = {'list', 'read_prediction', 'verify_objects'}
    name = operation{1};
    fields = struct();
    if strcmp(name, 'read_prediction')
        fields.prediction_id = fixture.prediction_id;
    end
    [~, raw] = nirs4all.nativeWorkspace('backup', name, fields, 'readOnly', true);
    file = fopen(['octave-' name '.json'], 'w');
    fprintf(file, '%s', raw);
    fclose(file);
end
