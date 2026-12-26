function text = listJSON(value)
%LISTJSON JSON list of text or numbers, or '' when VALUE is empty. JSON text passes through.
if isempty(value), text = ''; return; end
if ischar(value) && value(1) == '[', text = value; return; end
if ischar(value), value = {value}; elseif ~iscell(value), value = num2cell(value); end
text = nirs4all.nativeJSON(value);
end
