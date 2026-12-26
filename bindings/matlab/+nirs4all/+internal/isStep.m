function answer = isStep(value)
%ISSTEP Whether VALUE is one step by itself: a struct with its class or its method_id.
answer = isstruct(value) && isscalar(value) && (isfield(value, 'class') || isfield(value, 'method_id'));
end
