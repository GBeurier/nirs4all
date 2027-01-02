function X = x(data, selector, include_augmented)
%X The spectra of the selected rows, with sources side by side. See nirs4all.rows.
if nargin < 2, selector = struct(); end
if nargin < 3, include_augmented = true; end
data = nirs4all.internal.asDataset(data); table = nirs4all.rows(data, selector, include_augmented);
blocks = data.spectra(table.position); X = [blocks{:}];
end
