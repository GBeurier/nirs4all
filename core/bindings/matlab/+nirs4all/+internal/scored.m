function value = scored(name, params, measured, predicted, rows)
%SCORED The number that a metric of the user gives, see metric.m. A function file with three arguments gets PARAMS. A class is
%   its place in the classes of the run, from 0: a fourth argument gets their names in class_names, a list for each target. An
%   anonymous function gets this record as its third argument, and an object in its property class_names.
info = struct('class_names', {{}}); if isfield(rows, 'class_names'), info.class_names = rows.class_names; end
if strcmp(name, 'anonymous')
    score = rebuilt(params.function, params.values); more = {info}; value = score(measured, predicted, more{1:nargin(score) - 2});
elseif exist(name, 'class') == 8
    own = feval(name);
    for one = fieldnames(params).', own.(one{1}) = params.(one{1}); end
    if any(strcmp(properties(own), 'class_names')), own.class_names = info.class_names; end
    value = own.score(measured, predicted);
elseif nargin(name) > 3, value = feval(name, measured, predicted, params, info);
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
