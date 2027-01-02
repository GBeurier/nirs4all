function value = scored(name, params, measured, predicted)
%SCORED The number that a metric of the user gives, see metric.m. A function file with three arguments gets PARAMS.
if strcmp(name, 'anonymous'), score = rebuilt(params.function, params.values); value = score(measured, predicted);
elseif exist(name, 'class') == 8
    own = feval(name);
    for one = fieldnames(params).', own.(one{1}) = params.(one{1}); end
    value = own.score(measured, predicted);
elseif nargin(name) > 2, value = feval(name, measured, predicted, params);
else, value = feval(name, measured, predicted);
end
if ~isscalar(value) || ~(isnumeric(value) || islogical(value)), error('the metric %s gives no single number', name); end
value = double(value);
end

% The function of the user with the values that it held.
function found = rebuilt(text_, values_)
for name_ = fieldnames(values_).', eval([name_{1} ' = values_.(name_{1});']); end
found = eval(text_);
end
