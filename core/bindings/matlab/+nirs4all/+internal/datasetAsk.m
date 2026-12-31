function value = datasetAsk(data, name, options)
%DATASETASK Only the declarations and selector go to IO.
request = struct('view', data.view, 'options', options);
answer = nirs4all.internal.call(name, struct(), nirs4all.internal.toJSON(request, true));
value = answer.answer;
end
