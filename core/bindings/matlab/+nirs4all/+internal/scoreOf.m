function value = scoreOf(results, select, predictions, key, o)
%SCOREOF One score of a model or of predictions. KEY is the option that names a score or holds a metric of the user.
pairs = {'what', '"score"'};
if isfield(o, key)
    metric = nirs4all.internal.metric(o.(key)); if isstruct(metric), name = 'metric'; else, name = 'score'; end
    pairs = [pairs {name, nirs4all.internal.toJSON(metric)}];
end
if isfield(o, 'partition'), pairs = [pairs {'partition', jsonencode(o.partition)}]; end
found = nirs4all.internal.decode(results.ask(select, nirs4all.internal.object(pairs{:}), predictions).record);
value = found.value;
if isempty(value), value = NaN; if ~isempty(found.reason), warning('nirs4all:Core', '%s', found.reason); end, end
end
