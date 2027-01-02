function X = matrix(X, what)
%MATRIX One row of numbers for each sample. NaN is a missing value.
if ~isnumeric(X) || ~isreal(X) || ~ismatrix(X) || isempty(X)
    error('nirs4all:Argument', '%s must be a numeric matrix that is not empty', what);
end
if any(isinf(X(:))), error('nirs4all:Argument', '%s has an infinite value: write NaN for a missing one', what); end
if isa(X, 'int64') || isa(X, 'uint64')
    if any(abs(double(X(:))) >= 2^53), error('nirs4all:Argument', '%s has an integer of 2^53 or more, which a double rounds', what); end
end
X = full(double(X));
end
