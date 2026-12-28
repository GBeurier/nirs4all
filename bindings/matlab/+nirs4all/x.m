function X = x(data, varargin)
%X The spectra of the selected rows, with sources side by side. See nirs4all.rows.
table = nirs4all.rows(data, varargin{:});
blocks = nirs4all.internal.datasetMatrices(data, table.position);
X = [blocks{:}];
end
