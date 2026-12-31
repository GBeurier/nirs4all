function made = bind_training_runtimes(training_request, request)
%BIND_TRAINING_RUNTIMES Name the prepared runtimes of a training in its request.
made = nirs4all.command('bind_training_runtimes', struct('training_request', training_request), request);
end
