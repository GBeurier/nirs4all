function showWarnings(answer)
%SHOWWARNINGS Give the field 'warnings' of an answer of Core as warnings.
if ~isstruct(answer) || ~isfield(answer, 'warnings') || isempty(answer.warnings), return; end
messages = cellstr(answer.warnings);
for k = 1:numel(messages), warning('nirs4all:Pipeline', '%s', messages{k}); end
end
