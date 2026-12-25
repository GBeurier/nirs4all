function [result, nativeJson, cli] = workflowCli(cli, operation, record, flags)
%WORKFLOWCLI Transport strict JSON to the native aggregate workflow CLI.
%   RECORD is JSON text, a PublicDataset or a value encoded with every digit.
%   NATIVEJSON is the exact owner reply and RESULT its decoded presentation.
cli = nirs4all.nativeCli(cli);
directory = tempname(); mkdir(directory);
cleanup = onCleanup(@() rmdir(directory, 's')); %#ok<NASGU>
input = fullfile(directory, 'input.json'); output = fullfile(directory, 'output.json');
file = fopen(input, 'wb');
if file < 0, error('nirs4all:WorkflowIO', 'Cannot write workflow request'); end
payload = nirs4all.datasetJSON(record);
count = fwrite(file, unicode2native(payload, 'UTF-8'), 'uint8');
if fclose(file) ~= 0 || count < numel(payload), error('nirs4all:WorkflowIO', 'Incomplete workflow request'); end
args = {char(cli), operation, '--output', output};
if ~isempty(record), args=[args {'--input', input}]; end
names = fieldnames(flags);
for k = 1:numel(names)
    args{end+1} = ['--' strrep(names{k}, '_', '-')]; %#ok<AGROW>
    args{end+1} = char(flags.(names{k})); %#ok<AGROW>
end
quoted = cellfun(@shellQuote, args, 'UniformOutput', false);
[status, detail] = system([strjoin(quoted, ' ') ' 2>&1']);
if status ~= 0, error('nirs4all:NativeWorkflow', '%s', strtrim(detail)); end
if ~isempty(detail), warning('nirs4all:NativeWorkflow', '%s', strtrim(detail)); end
nativeJson = fileread(output);
result = nirs4all.fromNativeJSON(nativeJson);
end

function value = shellQuote(value)
if ispc
    if any(value == '"') || any(value == '%') || any(value == newline)
        error('nirs4all:WorkflowArgument', 'Unsupported Windows argument character');
    end
    value = ['"' value '"'];
else
    value = ['''' strrep(value, '''', '''"''"''') ''''];
end
end
