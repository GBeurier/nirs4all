function rows = matrixRows(X)
%MATRIXROWS Split a matrix into the cell of rows that nativeJSON keeps as rows.
rows = num2cell(X, 2);
if size(X, 2) == 1, rows = num2cell(rows); end
end
