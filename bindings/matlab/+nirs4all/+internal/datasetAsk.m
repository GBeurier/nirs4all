function value = datasetAsk(data, name, options)
%DATASETASK Only the declarations and selector go to IO.
request = struct('view', data.view, 'ask', name, 'options', options);
answer = nirs4all.internal.call('dataset-view', struct(), nirs4all.internal.toJSON(request, true));
value = answer.answer;
end
