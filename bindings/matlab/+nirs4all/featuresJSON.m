function text = featuresJSON(X)
%FEATURESJSON Encode a finite samples-by-features matrix as exact JSON rows.
if ~isnumeric(X) || ~isreal(X) || ~ismatrix(X) || any(~isfinite(X(:)))
    error('nirs4all:Features', 'Finite numeric matrix required');
end
text = nirs4all.matrixJSON(double(X));
end
