function scores = diagnostics(request)
%DIAGNOSTICS Scores for a task with truth and predicted arrays, or folds and a metric.
%   Use prediction_kind 'probabilities' and class_labels in column order for class probabilities.
options = struct('methods_library', nirs4all.internal.library());
scores = nirs4all.internal.numbers(nirs4all.internal.call('diagnostics', options, nirs4all.internal.toJSON(request)));
end
