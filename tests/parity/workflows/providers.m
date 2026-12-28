addpath(getenv('NIRS4ALL_MATLAB'));
for runtime = {'python', 'r'}
    name = runtime{1};
    if strcmp(name, 'python')
        provider = @nirs4all.prepare_python_runtime;
        args = {getenv('NIRS4ALL_PYTHON_BASE'), getenv('NIRS4ALL_UV'), getenv('NIRS4ALL_WHEELHOUSE')};
    else
        provider = @nirs4all.prepare_r_runtime;
        args = {getenv('NIRS4ALL_R_BUNDLE')};
    end
    lock = fileread(getenv(['NIRS4ALL_' upper(name) '_LOCK']));
    if strcmp(name, 'python')
        [~, resolved] = nirs4all.resolve_python_runtime(fileread('requirements.json'), args{:});
        lock = fileread('approved.json');
    else
        [~, resolved] = nirs4all.resolve_r_runtime(fileread('r-requirements.json'), args{:});
    end
    assert(isequal(jsondecode(resolved, 'makeValidName', false), ...
                   jsondecode(lock, 'makeValidName', false)));
    lock = resolved;
    second = provider(lock, 'second', args{:});
    assert(second.reused);
    try
        provider(lock, 'second', args{:}, 'restore_inventory_sha256', repmat('0', 1, 64));
        error('Unexpected restore');
    catch failure
        assert(~isempty(strfind(failure.message, 'runtime_inventory_mismatch')));
    end
    [~, raw] = provider(lock, 'third', args{:}, 'restore_inventory_sha256', second.inventory.lock_sha256);
    file = fopen(['third-' name '.json'], 'w');
    fprintf(file, '%s', raw);
    fclose(file);
end

[restored, raw] = nirs4all.restore_runtimes('history', fileread('restore.json'), 'restored');
assert(numel(restored.prepared) == 2);
file = fopen('restored-octave.json', 'w');
fprintf(file, '%s', raw);
fclose(file);
[~, raw] = nirs4all.bind_training_runtimes('training.json', fileread('binding.json'));
file = fopen('bound-octave.json', 'w');
fprintf(file, '%s', raw);
fclose(file);
