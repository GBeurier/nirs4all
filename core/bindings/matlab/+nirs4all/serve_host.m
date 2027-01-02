function serve_host()
%SERVE_HOST Run the operators of Octave for a recipe of any language.
%   Core starts it in octave-cli when a recipe names octave:<function>, a function that returns a
%   nirs4all.controller. The variable NIRS4ALL_HOST_OCTAVE names the octave-cli to use. The frames are those
%   of docs/host_programs.md. MATLAB cannot read bytes from its standard input.
answer(struct('protocol', 1, 'language', 'octave', 'version', ['Octave ' version()]), []);
fitted = {};
while true
    sizes = double(fread(stdin, 4, 'int64=>int64', 0, 'ieee-le'));
    if numel(sizes) < 4, return; end
    text = native2unicode(fread(stdin, sizes(1), 'uint8=>uint8').', 'UTF-8');
    call = nirs4all.internal.fromJSON(text, 'makeValidName', false);
    x = numbers(sizes(2), call.rows.x); y = numbers(sizes(3), call.rows.y);
    state = uint8([]); if sizes(4) >= 0, state = fread(stdin, sizes(4), 'uint8=>uint8'); end
    fields = struct(); block = []; metric = isfield(call.task, 'role') && isequal(call.task.role, 'metric');
    try
        if ~metric && ~any(strcmp(call.action, {'release', 'render'})), made = controllerOf(call.operator); end
        if any(strcmp(call.action, {'predict', 'predict_proba', 'transform', 'mask', 'export'})), model = fitted{call.handle}; end
        switch call.action
            case 'render'
                picture = feval(call.operator, call.params.chart);
                if ischar(picture)
                    fields.result = 'svg'; block = unicode2native(picture, 'UTF-8');
                elseif isstruct(picture)
                    fields.result = picture.format; block = picture.content;
                    if ischar(block), block = unicode2native(block, 'UTF-8'); end
                else
                    fields.result = call.params.format;
                    block = bytesOf(picture, fields.result);
                end
            case 'describe'
                if metric
                    if isMetric(call.operator), fields.operator = struct('roles', {{}}, 'library', libraryOf(call.operator)); end
                elseif ~isempty(made), fields.operator = described(made, call.operator, completed(made, call)); end
            case 'score', fields.result = nirs4all.internal.scored(call.operator, call.params, y, x, call.rows);
            case 'split'
                [model, fields] = learned(made, call, x, y);
                fields.folds = cellfun(@foldRows, model.state, 'UniformOutput', false);
            case 'fit'
                [model, fields] = learned(made, call, x, y); fitted{end+1} = model; fields.handle = numel(fitted);
            case 'load'
                model = saved(state); fitted{end+1} = model; fields = classesOf(model); fields.handle = numel(fitted);
            case {'predict', 'predict_proba', 'transform', 'mask'}
                if strcmp(call.task.role, 'augmenter'), model.seed = call.task.seed; end
                seedDraws(model.seed); found = []; info = call.rows; info.seed = model.seed;
                if strcmp(call.action, 'mask')
                    found = asked(made.keep, model.state, x, y, info);
                elseif strcmp(call.action, 'transform'), found = asked(made.transform, model.state, x, info);
                elseif strcmp(call.action, 'predict') && ~isempty(made.predict), found = asked(made.predict, model.state, x, info);
                elseif ~isempty(made.predict_proba), found = asked(made.predict_proba, model.state, x, info); end
                if strcmp(call.action, 'predict') && isempty(made.predict), [~, best] = max(found, [], 2); found = model.classes(best)(:); end
                if ~isempty(found), [fields.shape, block] = written(double(found), size(x, 1)); end
            case 'export', block = bytesOf(model);
            case 'release', fitted{call.handle} = [];
            otherwise, error('the Octave program does not answer %s', call.action);
        end
    catch failure
        fields = struct('error', struct('message', failure.message, 'refused', true)); block = [];
    end
    answer(fields, block);
end
end

% A metric is an anonymous function, an object with a method score, or a function on the path.
function found = isMetric(name)
found = strcmp(name, 'anonymous') || any(name == '.') || any(exist(name) == [2 3 5 103]) || exist(name, 'class') == 8;
end

% The controller of a function, or [] when Octave has no such function.
function made = controllerOf(name)
made = [];
if exist(name, 'class') == 8
    object = feval(name);
    made = object.controller();
elseif ~any(name == '.') && ~any(exist(name) == [2 3 5 103]), return;
elseif exist(name, 'file') == 2 && nargin(name) == 1
    made = nirs4all.controller('transform', @(params, x) feval(name, x), 'params', struct());
else
    made = feval(name);
end
if ~isstruct(made) || ~isfield(made, 'kind') || ~strcmp(made.kind, 'controller')
    error('%s returns no nirs4all.controller', name);
end
end

function operator = described(made, name, given)
roles = {}; learns = {'none', 'optional'}; capabilities = {}; y = 'optional'; params = {};
if ~isempty(made.split), roles = {'splitter'};
elseif ~isempty(made.keep), roles = {'sample_filter'};
elseif isempty(made.predict) && isempty(made.predict_proba), roles = {'transformer', 'augmenter'};
else
    y = 'required';
    if any(strcmp(made.task, 'regression')), roles{end+1} = 'regressor'; end
    if any(strcmp(made.task, 'classification')), roles{end+1} = 'classifier'; end
end
for f = {made.predict, made.predict_proba, made.transform}
    if ~isempty(f{1}) && nargin(f{1}) > 2, capabilities{end+1} = 'labelled_rows'; break; end
end
if isempty(made.fit), capabilities{end+1} = 'stateless'; end
if isempty(made.params)
    capabilities{end+1} = 'open_params';
else
    for one = fieldnames(made.params).'
        params{end+1} = struct('name', one{1}, 'type', 'any', 'default', made.params.(one{1})); %#ok<AGROW>
    end
end
operator = struct('roles', {roles}, 'capabilities', {capabilities}, 'params', {params}, 'library', libraryOf(name), ...
    'inputs', struct('y', y, 'groups', 'optional', 'sample_weight', learns{made.weights + 1}));
if made.metadata_only, operator.inputs = struct('x', 'none', 'y', 'none', 'metadata', 'required'); end
if isa(made.columns, 'function_handle'), made.columns = made.columns(given); end
if ~isempty(made.columns), operator.columns = made.columns; end
if exist(name) == 2, digest = hash('sha256', fileread(which(name))); operator.code = digest(1:12); end
end

% The package of a function with its version, or Octave for its own functions. NaN for a file of the user.
function library = libraryOf(name)
library = NaN; file = '';
if any(exist(name) == [2 3]), file = which(name); end
inside = @(folder) ~isempty(folder) && strncmp(file, [folder filesep], numel(folder) + 1);
for one = pkg('list')
    if inside(one{1}.dir) || inside(one{1}.archprefix), library = [one{1}.name ' ' one{1}.version]; return; end
end
if exist(name) == 5 || inside(matlabroot), library = ['Octave ' version()]; end
end

% The parameters of the recipe, with the defaults of the others.
function params = completed(made, call)
params = made.params; if isempty(params), params = struct(); end
for name = fieldnames(call.params).'
    if ~isempty(made.params) && ~isfield(made.params, name{1})
        error('%s has no parameter %s: it has %s', call.operator, name{1}, strjoin(fieldnames(made.params).', ', '));
    end
    params.(name{1}) = call.params.(name{1});
end
end

function [model, fields] = learned(made, call, x, y)
params = completed(made, call);
model = struct('classes', [], 'state', {params}, 'seed', 0); role = ''; names = struct('regressor', 'regression', 'classifier', 'classification');
if isfield(call.task, 'role') && ischar(call.task.role), role = call.task.role; end
if isfield(call.task, 'seed') && ~isempty(call.task.seed) && ~isnan(call.task.seed), model.seed = call.task.seed; end
if strcmp(role, 'classifier'), model.classes = unique(y(:)).'; end
if size(y, 2) > 1 && isfield(names, role) && ~made.multi_output
    error('%s learns one target, and the dataset has %d', call.operator, size(y, 2));
end
info = call.rows; info.seed = model.seed; info.classes = model.classes; info.task = 'transformation';
if isfield(names, role), info.task = names.(role); end
info.weights = call.rows.sample_weight(:);
fields = classesOf(model);
fit = made.fit; if ~isempty(made.split), fit = made.split; end
if isempty(fit), return; end
before = seedDraws(model.seed);
[model.state, count] = asked(fit, x, y, params, info);
received = {}; if count > 3, received{end+1} = 'info.seed'; end
if ~isequal(before, draws()), received{end+1} = 'rand and randn'; end
if ~isempty(received), fields.seeded = received; end
end

function [found, count] = asked(f, varargin)
count = nargin(f); if count < 0, count = numel(varargin); end
found = f(varargin{1:min(count, numel(varargin))});
end

function fold = foldRows(fold)
fold.train = num2cell(fold.train - 1);
fold.validation = num2cell(fold.validation - 1);
end

function fields = classesOf(model)
fields = struct(); if ~isempty(model.classes), fields.classes = num2cell(model.classes); end
end

function states = seedDraws(seed)
rand('twister', seed); randn('twister', seed); states = draws();
end

function states = draws()
states = {rand('twister'), randn('twister')};
end

function values = numbers(bytes, shape)
values = [];
if bytes >= 0, values = reshape(fread(stdin, bytes / 8, 'double=>double', 0, 'ieee-le'), shape(2), shape(1)).'; end
end

function [shape, block] = written(found, rows)
if size(found, 1) ~= rows, error('the model gives %d rows for %d', size(found, 1), rows); end
shape = size(found); found = found.'; block = typecast(found(:).', 'uint8');
end

function answer(fields, block)
text = unicode2native(nirs4all.internal.toJSON(fields, true), 'UTF-8'); lengths = int64([numel(text) numel(block)]);
if isempty(block), lengths(2) = -1; end
fflush(stdout); fwrite(stdout, 'N4AHOST1', 'uint8'); fwrite(stdout, lengths, 'int64', 0, 'ieee-le');
fwrite(stdout, text, 'uint8'); fwrite(stdout, block, 'uint8'); fflush(stdout);
end

function bytes = bytesOf(model, format)
file = tempname();
if nargin == 1, save('-binary', file, 'model');
else, file = [file '.' format]; print(model, file, ['-d' format]); end
remove = onCleanup(@() delete(file));
id = fopen(file, 'r'); bytes = fread(id, Inf, 'uint8=>uint8').'; fclose(id);
end

function model = saved(bytes)
file = tempname(); remove = onCleanup(@() delete(file));
id = fopen(file, 'w'); fwrite(id, bytes, 'uint8'); fclose(id);
held = load('-binary', file, 'model'); model = held.model;
end
