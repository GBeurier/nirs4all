function results = open_results(path)
%OPEN_RESULTS The results that result.save wrote, in a folder or in a .zip file, or those of a .n4a file.
%   Nothing is trained or scored again.
%
%   Example:
%     result.save('first');
%     again = nirs4all.open_results('first');
%     again.best.score('test.rmse')
results = nirs4all.internal.Results({nirs4all.internal.fullPath(path)}, {}); results.recall({}, 'facts');
end
