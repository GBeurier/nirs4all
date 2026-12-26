function [answer, text] = call(command, options, record, file)
%CALL The one way to Core: its program reads a request in a file and writes its answer in another one.
%   OPTIONS is a struct with one field for each option; an empty one is left out. RECORD is JSON text, or
%   '' for none. TEXT is the exact answer, and the field native_json of ANSWER holds it. With FILE, Core
%   writes this file, and ANSWER is its path.
if nargin < 3, record = ''; end
if nargin < 4, file = ''; end
directory = tempname(); mkdir(directory);
cleanup = onCleanup(@() rmdir(directory, 's')); %#ok<NASGU>
output = file; if isempty(file), output = fullfile(directory, 'output'); end
arguments = {program(), command, '--output', output};
if ~isempty(record)
    input = fullfile(directory, 'input.json'); write(input, unicode2native(record, 'UTF-8'));
    arguments = [arguments {'--input', input}];
end
for name = fieldnames(options).'
    value = options.(name{1});
    if isempty(value), continue; end
    if ~ischar(value), value = nirs4all.internal.toJSON(value); end
    arguments = [arguments {['--' strrep(name{1}, '_', '-')], value}]; %#ok<AGROW>
end
quoted = cellfun(@quote, arguments, 'UniformOutput', false);
[status, said] = system([environment() strjoin(quoted, ' ') ' 2>&1']);
said = strtrim(said);
if status ~= 0, error('nirs4all:Core', '%s', regexprep(said, '(^|\n)Core archive refusal: ', '$1')); end
if ~isempty(said), warning('nirs4all:Core', '%s', said); end
if ~isempty(file), answer = file; text = ''; return; end
text = fileread(output); answer = text;
if isempty(regexp(text, '^\s*[\[{"0-9tfn-]', 'once')), return; end
answer = nirs4all.internal.fromJSON(text);
if isstruct(answer) && isscalar(answer), answer.native_json = text; end
end

function path = program()
name = getenv('NIRS4ALL_CORE_CLI');
if isempty(name), name = 'nirs4all-core-archive'; end
places = [{''} strsplit(getenv('PATH'), pathsep)]; endings = {''}; if ispc, endings = {'', '.exe'}; end
for place = places
    for ending = endings
        path = fullfile(place{1}, [name ending{1}]);
        if exist(path, 'file') == 2, path = nirs4all.internal.fullPath(path); return; end
    end
end
error('nirs4all:Core', 'The program of Core, %s, is not there: set NIRS4ALL_CORE_CLI to its path', name);
end

% Core runs the operators `octave:name` of a recipe in a program of this Octave, with this path. A program
% that the user chose stays. MATLAB cannot read bytes from its standard input.
function text = environment()
text = '';
if exist('OCTAVE_VERSION', 'builtin') ~= 5 || ispc || ~isempty(getenv('NIRS4ALL_HOST_OCTAVE')), return; end
own = fullfile(OCTAVE_HOME(), 'bin', 'octave-cli');
if exist(own, 'file') ~= 2, return; end
text = ['NIRS4ALL_HOST_OCTAVE=' quote(own) ' OCTAVE_PATH=' quote(path()) ' '];
end

function write(name, bytes)
file = fopen(name, 'wb');
if file < 0, error('nirs4all:Core', 'Cannot write the request %s', name); end
count = fwrite(file, bytes, 'uint8');
if fclose(file) ~= 0 || count < numel(bytes), error('nirs4all:Core', 'The disk has no place for the request'); end
end

function value = quote(value)
if ispc
    if any(value == '"') || any(value == '%') || any(value == newline)
        error('nirs4all:Core', 'Windows does not take this argument: %s', value);
    end
    value = ['"' value '"'];
else
    value = ['''' strrep(value, '''', '''"''"''') ''''];
end
end
