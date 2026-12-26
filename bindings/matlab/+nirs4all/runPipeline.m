function model = runPipeline(dataset, recipe, varargin)
%RUNPIPELINE Execute native catalog pipeline CV/OOF/selection/full refit.
%   'folds' lists the folds: a struct array with fold_id, train_sample_ids and
%   validation_sample_ids (cell arrays of sample IDs).
%   'scoreData' is a dataset with the rows that score the trials of 'tuning': no model
%   learns from them. 'calibrationData' is a dataset with the rows that calibrate the
%   intervals of each trial, for a metric as conformal_mean_width: they train and score
%   nothing. 'testData' is a dataset with test rows.
%   'searchCheckpoint' names a file that keeps the finished trials of 'tuning'. A
%   run that finds this file continues its search.
%   'nJobs' is the number of workers of the cross-validation, and -1 is one for each
%   processor. The scores do not depend on it. 'checkpoint' names a file that keeps the
%   finished folds: the same call goes on after a stop. 'workspace' names the folder of a
%   workspace, created when it is absent, which keeps the run, also a failed one.
model = nirs4all.NativePipeline.fit(recipe, dataset, varargin{:});
end
