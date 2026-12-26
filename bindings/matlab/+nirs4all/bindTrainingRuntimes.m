function made = bindTrainingRuntimes(trainingRequest, request)
%BINDTRAININGRUNTIMES Name the prepared runtimes of a training in its request.
made = nirs4all.command('runtime-bind-training', struct('training_request', trainingRequest), request);
end
