function text = object(varargin)
%OBJECT JSON object of pairs: a name and a JSON text. An empty text is left out.
names = varargin(1:2:end); texts = varargin(2:2:end);
given = ~cellfun(@isempty, texts);
fields = cellfun(@(name, value) [jsonencode(name) ':' value], names(given), texts(given), 'UniformOutput', false);
text = ['{' strjoin(fields, ',') '}'];
end
