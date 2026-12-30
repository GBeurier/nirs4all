function [answer, text] = call(command, options, record, file, follow)
%CALL The one way to Core: its program reads a request in a file and writes its answer in another one.
%   OPTIONS is a struct with one field for each option; an empty one is left out. RECORD is JSON text, or
%   '' for none. TEXT is the exact answer, and the field native_json of ANSWER holds it. With FILE, Core
%   writes this file, and ANSWER is its path. FOLLOW has the functions that receive the finished tasks (task)
%   and the finished trials (trials) of a run.
if nargin < 3, record = ''; end
if nargin < 4, file = ''; end
if nargin < 5, follow = struct(); end
directory = tempname(); mkdir(directory);
cleanup = onCleanup(@() rmdir(directory, 's')); %#ok<NASGU>
output = file; if isempty(file), output = fullfile(directory, 'output'); end
commandArgs = {program(), command, '--output', output};
if ~isempty(record)
    input = fullfile(directory, 'input.json'); write(input, unicode2native(record, 'UTF-8'));
    commandArgs = [commandArgs {'--input', input}];
end
for name = fieldnames(options).'
    value = options.(name{1});
    if isempty(value), continue; end
    if ~ischar(value), value = nirs4all.internal.toJSON(value); end
    commandArgs = [commandArgs {['--' strrep(name{1}, '_', '-')], value}]; %#ok<AGROW>
end
if ~isempty(fieldnames(follow)), stop = fullfile(directory, 'stop'); commandArgs = [commandArgs {'--stop', stop}]; end
if isfield(follow, 'task'), commandArgs = [commandArgs {'--progress', 'stderr'}]; end
if isfield(follow, 'trials'), commandArgs = [commandArgs {'--trials', 'stderr'}]; end
quoted = cellfun(@quote, commandArgs, 'UniformOutput', false); line = [environment() strjoin(quoted, ' ') ' 2>&1'];
if isempty(fieldnames(follow)), [status, said] = system(line); else, said = followed(line, follow, stop); status = exist(output, 'file') ~= 2; end
said = strtrim(said);
if status ~= 0, error('nirs4all:Core', '%s', regexprep(said, '(^|\n)Core archive refusal: ', '$1')); end
if ~isempty(said), warning('nirs4all:Core', '%s', said); end
if ~isempty(file), answer = file; text = ''; return; end
text = fileread(output); answer = text;
if isempty(regexp(text, '^\s*[\[{"0-9tfn-]', 'once')), return; end
answer = nirs4all.internal.fromJSON(text);
if isstruct(answer) && isscalar(answer), answer.native_json = text; end
end

% Give each finished task and the trials to the functions of the user, while the program runs. An error of
% these functions stops the run, and so does false from trials.
function said = followed(line, follow, stop)
if exist('popen') == 0, error('nirs4all:Core', 'MATLAB does not give the lines of a running program: progress and progress_callback need Octave'); end %#ok<EXIST>
lines = popen(line, 'r'); said = ''; failure = [];
cleanup = onCleanup(@() ended(lines, stop)); %#ok<NASGU>
while ischar(one = fgetl(lines))
    word = regexp(one, '^nirs4all-(task|trials) ', 'tokens', 'once');
    if isempty(word), said = [said one newline]; continue; end %#ok<AGROW>
    if exist(stop, 'file') == 2, continue; end
    told = nirs4all.internal.fromJSON(one(numel(word{1}) + 11:end)); goes = true;
    try
        if strcmp(word{1}, 'task'), follow.task(told); else, goes = follow.trials(told); end
    catch failure
        goes = false;
    end
    if isequal(goes, false), fclose(fopen(stop, 'w')); end
end
if ~isempty(failure), rethrow(failure); end
end

% The program stops too when the user interrupts this function.
function ended(lines, stop)
if ~feof(lines), fclose(fopen(stop, 'w')); end
pclose(lines);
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
