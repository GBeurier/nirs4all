function [text, flags, operands] = sent(value, flags)
%SENT How a request names a dataset. Its file goes in the option data of FLAGS. OPERANDS are the other inputs of the steps.
data = nirs4all.internal.asDataset(value); file = data.file(); operands = data.operands;
if ~isfield(flags, 'data'), flags.data = {}; end
at = find(cellfun(@(one) strcmp(one.path, file.path), flags.data), 1);
if isempty(at), flags.data{end + 1} = file; at = numel(flags.data); end
text = sprintf('{"frame":%d}', at - 1);
end
