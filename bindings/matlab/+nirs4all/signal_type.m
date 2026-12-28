function signal = signal_type(data, src, redetect)
%SIGNAL_TYPE The declared signal, or the one Methods detects on training spectra.
%   Give true for REDETECT to ignore a declaration. SRC starts at one.
if nargin < 2, src = 1; end
if nargin < 3, redetect = false; end
info = nirs4all.internal.datasetAsk(data, 'dataset_signal_info', struct('src', src - 1, 'redetect', redetect));
if ~info.detect, signal = info.signal; return; end
matrices = nirs4all.internal.datasetMatrices(data);
X = matrices{src}(info.position + 1, :).';
[place, cleanup] = nirs4all.internal.temporary(typecast(X(:), 'uint8')); %#ok<ASGLU>
info.position = nirs4all.internal.cells(info.position);
if isempty(info.bands), info.bands = NaN; else, info.bands = nirs4all.internal.cells(info.bands); end
answer = nirs4all.internal.call('dataset-signal', struct('matrix', place, 'methods_library', nirs4all.internal.library()), nirs4all.internal.toJSON(info, true));
signal = answer.signal;
end
