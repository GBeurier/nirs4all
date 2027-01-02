function [answer, text] = call(command, options, record, file, follow)
%CALL The one way to Core: its program reads a request in a file and writes its answer in another one.
%   OPTIONS is a struct with one field for each option; an empty one is left out. Its field data has the temporary
%   folders of the datasets, see sent.m. RECORD is JSON text, '' for none, or a struct for writeFrame. TEXT is the exact
%   answer, and the field native_json of ANSWER holds it. When Core answers with a frame, ANSWER is that of readFrame.
%   With FILE, Core writes this file, and ANSWER is its path. FOLLOW has the functions that receive the finished tasks (task) and the finished trials (trials) of a run.
if nargin < 3, record = ''; end
if nargin < 4, file = ''; end
if nargin < 5, follow = struct(); end
own = nirs4all.internal.Folder();
output = file; if isempty(file), output = own.at('output'); end
commandArgs = {program(), command, '--output', output};
if ~isempty(record)
    input = own.at('input'); commandArgs = [commandArgs {'--input', input}];
    if isstruct(record), nirs4all.internal.writeFrame(input, record); else, nirs4all.internal.writeBytes(input, unicode2native(record, 'UTF-8')); end
end
if isfield(options, 'data')
    for one = options.data, commandArgs = [commandArgs {'--data', one{1}.at('data')}]; end %#ok<AGROW>
    options = rmfield(options, 'data');
end
for name = fieldnames(options).'
    value = options.(name{1});
    if isempty(value), continue; end
    if ~ischar(value), value = nirs4all.internal.toJSON(value); end
    commandArgs = [commandArgs {['--' strrep(name{1}, '_', '-')], value}]; %#ok<AGROW>
end
if ~isempty(fieldnames(follow)), stop = own.at('stop'); commandArgs = [commandArgs {'--stop', stop}]; end
if isfield(follow, 'task'), commandArgs = [commandArgs {'--progress', 'stderr'}]; end
if isfield(follow, 'trials'), commandArgs = [commandArgs {'--trials', 'stderr'}]; end
quoted = cellfun(@quote, commandArgs, 'UniformOutput', false); line = [environment() strjoin(quoted, ' ') ' 2>&1'];
if isempty(fieldnames(follow)), [status, said] = system(line); else, said = followed(line, follow, stop); status = exist(output, 'file') ~= 2; end
said = strtrim(said);
if status ~= 0, error('nirs4all:Core', '%s', regexprep(said, '(^|\n)Core archive refusal: ', '$1')); end
if ~isempty(said), warning('nirs4all:Core', '%s', said); end
if ~isempty(file), answer = file; text = ''; return; end
if nirs4all.internal.isFrame(output), answer = nirs4all.internal.readFrame(output); text = ''; return; end
text = native2unicode(nirs4all.internal.readBytes(output), 'UTF-8'); answer = text;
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
