function model = runPipeline(dataset, recipe, varargin)
%RUNPIPELINE Execute native catalog pipeline CV/OOF/selection/full refit.
%   'folds' lists the folds: a struct array with fold_id, train_sample_ids and
%   validation_sample_ids (cell arrays of sample IDs).
model = nirs4all.NativePipeline.fit(recipe, dataset, varargin{:});
end
