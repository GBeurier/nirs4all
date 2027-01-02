function signal = signal_type(data, src, redetect)
%SIGNAL_TYPE The declared signal, or the one Methods detects on training spectra.
%   Give true for REDETECT to ignore a declaration. SRC starts at one.
if nargin < 2, src = 1; end
if nargin < 3, redetect = false; end
data = nirs4all.internal.asDataset(data);
[names, columns, asked] = data.ask('dataset_signal_info', {'src', nirs4all.internal.toJSON(src - 1), 'redetect', jsonencode(logical(redetect))}, {});
info = nirs4all.internal.asStruct(names, columns); if ~info.detect, signal = info.signal; return; end
blocks = data.spectra(info.position + 1); X = blocks{src}.';
nirs4all.internal.writeBytes(asked.at('matrix'), typecast(X(:), 'uint8'));
answer = nirs4all.internal.call('dataset-signal', struct('input', asked.at('answer'), 'matrix', asked.at('matrix'), 'methods_library', nirs4all.internal.library()));
signal = answer.signal;
end
