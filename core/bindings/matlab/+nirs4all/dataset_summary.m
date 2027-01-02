function value = dataset_summary(data)
%DATASET_SUMMARY Counts, sources, task, classes, folds and effective settings.
%   folds has the same structs as the option folds of nirs4all.dataset. repetitions.groups has for each sample its name
%   and the positions of its scans, from one.
data = nirs4all.internal.asDataset(data); [names, columns] = data.ask('dataset_summary', {}, {});
lists = strncmp(names, 'fold.', 5) | strncmp(names, 'repetitions.', 12) | strcmp(names, 'fold_repetitions');
value = nirs4all.internal.asStruct(names(~lists), columns(~lists)); found = @(name) columns{strcmp(names, name)};

ids = nirs4all.internal.cells(value.folds, ''); turns = found('fold_repetitions'); folds = cell(1, numel(ids));
for k = 1:numel(ids)
    folds{k} = struct('fold_id', ids{k}, 'train_sample_ids', {found(sprintf('fold.%d.train', k - 1))}, 'validation_sample_ids', {found(sprintf('fold.%d.validation', k - 1))});
    if any(turns), folds{k}.metadata = struct('repetition', turns(k)); end
end
value.folds = [folds{:}];

keys_ = nirs4all.internal.cells(found('repetitions.key')); of_row = found('repetitions.group');
value.repetitions.groups = arrayfun(@(k) {keys_{k}; find(of_row == k - 1)}, 1:numel(keys_), 'UniformOutput', false);
end
