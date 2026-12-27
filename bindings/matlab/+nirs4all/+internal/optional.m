function text = optional(value, write)
%OPTIONAL JSON text of VALUE, or '' when the user gave none.
if nargin < 2, write = @nirs4all.internal.toJSON; end
text = ''; if ~isempty(value), text = write(value); end
end
