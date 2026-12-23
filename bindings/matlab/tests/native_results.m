function text = native_results(experiment)
% Return the exact JSON that the DAG-ML reader gives for an experiment directory.
output = [tempname() '.json'];
cleanup = onCleanup(@() delete(output)); %#ok<NASGU>
[status, detail] = system(sprintf('"%s" experiment-open --input "%s" --output "%s" 2>&1', ...
    getenv('NIRS4ALL_CORE_CLI'), experiment, output));
assert(status == 0, '%s', detail);
text = fileread(output);
end
