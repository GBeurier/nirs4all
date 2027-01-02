function given_predictions()
% The predictions of another program, scored as those of a run.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here)); addpath(fullfile(here, 'controllers'));
given = nirs4all.predictions([2; 3; 5], 'sample_ids', {'a', 'b', 'c'}, 'measured', [1; 3; 3], 'name', 'laboratory');
close(given.score('rmse'), sqrt(5 / 3)); close(given.score('mae'), 1); close(given.residuals, [1; 0; 2]);
scores = given.scores(); close(scores.value(find(strcmp(scores.metric, 'mae'), 1)), 1);
assert(~isempty(strfind(given.text(), 'laboratory'))); close(given.score(@largest_error), 2); %#ok<STREMP>

% Measured values can come later, in the order of the rows or with names.
later = nirs4all.predictions([2; 3; 5], 'sample_ids', {'a', 'b', 'c'}); assert(isempty(later.residuals));
close(later.with_measured(struct('sample_ids', {{'c', 'a', 'b'}}, 'y', [3; 1; 3])).residuals, [1; 0; 2]);
close(later.with_measured([1; NaN; 3]).score('rmse'), sqrt(5 / 2));
refused(@() later.with_measured([1; 2]), 'sample_ids');

% Classes are texts, and probabilities have a column for each.
truth = {'ripe'; 'green'; 'ripe'; 'ripe'}; guess = {'ripe'; 'green'; 'green'; 'ripe'};
given = nirs4all.predictions(guess, 'measured', truth); close(given.score('accuracy'), 3 / 4);
% Two of the three ripe ones, and the green one.
close(given.score('balanced_accuracy'), (2 / 3 + 1) / 2); assert(isequal(given.predicted(:), guess));
chances = [0.9 0.1; 0.2 0.8; 0.4 0.6; 0.7 0.3];
likely = nirs4all.predictions([], 'measured', truth, 'probabilities', chances, 'classes', {'ripe', 'green'});
[~, order] = ismember({'ripe', 'green'}, likely.classes); assert(isequal(likely.predicted(:), guess)); close(likely.probabilities(:, order), chances);
% Every ripe one has a higher probability than the green one.
close(likely.score('roc_auc'), 1);
even = nirs4all.predictions([], 'measured', {'a'; 'b'}, 'probabilities', [0.5 0.5; 0.5 0.5], 'classes', {'a', 'b'}); close(even.score('roc_auc'), 0.5);

% The scans of a sample are averaged before the scores.
scans = nirs4all.predictions([1; 3; 10; 12], 'sample_ids', {'a', 'a', 'b', 'b'}, 'measured', [2; 2; 10; 10]); joined = scans.average_scans();
assert(isequal(joined.sample_ids(:).', {'a', 'b'})); close(joined.predicted, [2; 11]); close(joined.n_scans, [2; 2]); close(joined.score('rmse'), sqrt(1 / 2));

% Values with two targets need their names.
refused(@() nirs4all.predictions([1 3; 2 4]), 'targets'); refused(@() nirs4all.predictions([1 3; 2 4], 'targets', {'oil'}), 'targets');
named = nirs4all.predictions([1 30; 2 40], 'targets', {'oil', 'ash'}, 'measured', struct('ash', [29; 41], 'oil', [1; 2])); close(named.residuals, [0 1; 0 -1]);

% The answer of Core keeps every number, text and missing value, and its positions count from one here.
head = ['{"record":{"name":"x"},"text":null,"files":[],"tables":[{"name":"t","rows":3,"notes":["told"],"columns":[' ...
    '{"name":"n","type":"f64","at":0,"size":24},{"name":"text","type":"text","at":24,"size":12,"values":["x","' char([98 108 195 169]) '"]},' ...
    '{"name":"yes","type":"bool","at":40,"size":3},{"name":"positions","type":"int","at":48,"size":24}]}]}'];
head = [uint8(head) repmat(uint8(' '), 1, mod(-numel(head), 8))]; numbers = [1 / 3, NaN, -Inf];
block = [typecast(numbers, 'uint8') typecast(uint32([1 4294967295 0]), 'uint8') zeros(1, 4, 'uint8') uint8([1 0 255]) zeros(1, 5, 'uint8') typecast([0 1 2], 'uint8')];
own = nirs4all.internal.Folder(); nirs4all.internal.writeBytes(own.at('answer'), [uint8('N4F1') typecast(uint32(numel(head)), 'uint8') head block]);
back = nirs4all.internal.readFrame(own.at('answer')); rows = back.tables(1);
assert(strcmp(back.record, '{"name":"x"}') && isequal(rows.notes, {'told'}) && isequal(rows.names, {'n', 'text', 'yes', 'positions'}));
assert(isequaln(rows.columns{1}, numbers(:)) && isequal(rows.columns{2}, {char([98 108 195 169]); ''; 'x'}));
assert(isequaln(rows.columns{3}, [1; 0; NaN]) && isequal(rows.columns{4}, [1; 2; 3]));
disp('given_predictions: the predictions of another program have the numbers computed by hand.');
end

function close(found, expected)
found = double(found); assert(isequal(size(found), size(expected)) && all(abs(found(:) - expected(:)) < 1e-9));
end

function refused(call, text)
try, call(); catch problem, assert(~isempty(strfind(problem.message, text)), problem.message); return; end %#ok<STREMP>
error('expected a refusal: %s', text);
end
