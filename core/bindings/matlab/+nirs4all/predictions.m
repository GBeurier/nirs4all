function made = predictions(predicted, varargin)
%PREDICTIONS The predictions of another program, to score them, to draw them or to put them beside a run.
%   PREDICTED has one line for each row and one column for each target: a matrix, a cell array of classes, or a
%   struct or a table with a name for each target. Options:
%     sample_ids     the names of the rows. A name that comes back is a sample with several scans
%     measured       the measured values, in the form of PREDICTED
%     probabilities  one column for each of classes. PREDICTED can then be []: the most probable class
%     classes        the names of the classes, in the order of the probabilities
%     targets        the names of the columns of several targets
%     metadata       a struct with one field for each column
%     name           the name of the model
%
%   Example:
%     mine = nirs4all.predictions([1; 2], 'sample_ids', {'a', 'b'}, 'measured', [1; 4], 'name', 'by hand');
%     mine.score('rmse')
%     both = result.add(mine);
o = nirs4all.internal.given({'sample_ids', 'measured', 'probabilities', 'classes', 'targets', 'metadata', 'name'}, varargin); o.predicted = predicted;
names = {}; columns = {}; said = {}; known = struct('predicted', {{}}, 'measured', {{}}, 'probabilities', {{}}, 'metadata', {{}});
if isfield(o, 'targets'), known.predicted = o.targets; known.measured = o.targets; end
if isfield(o, 'name'), said = {'name', jsonencode(o.name)}; end
if isfield(o, 'classes'), [text, known.probabilities] = nirs4all.internal.nameList(o.classes, 'classes'); said = [said {'classes', text}]; end
if isfield(o, 'sample_ids'), [~, ids] = nirs4all.internal.nameList(o.sample_ids, 'sample_ids'); names = {'sample_ids'}; columns = {ids(:)}; end
if isfield(o, 'probabilities') && isnumeric(o.probabilities) && ~isfield(o, 'classes'), error('nirs4all:Argument', 'Give classes, the name of each column of probabilities'); end
words = struct('predicted', 'predicted', 'measured', 'measured', 'probabilities', 'probability', 'metadata', 'metadata');
for part = fieldnames(words).'
    if ~isfield(o, part{1}) || isempty(o.(part{1})), continue; end
    [titles, values] = nirs4all.internal.targetColumns(words.(part{1}), o.(part{1}), known.(part{1}));
    if numel(titles) > 1 && ~any(titles{1} == '.'), error('nirs4all:Argument', 'Give targets, the name of each column of %s', part{1}); end
    names = [names titles]; columns = [columns values]; %#ok<AGROW>
end
made = nirs4all.internal.Predictions(nirs4all.internal.made('predictions', nirs4all.internal.predictionFrame(nirs4all.internal.object(said{:}), names, columns)));
end
