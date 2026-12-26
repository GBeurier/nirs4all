function rows = robustnessRows(report)
%ROBUSTNESSROWS The table of a robustness report: a cell array of structs, one for each scenario and part.
answer = nirs4all.internal.call('robustness-report', struct('format', 'json'), nirs4all.internal.untouched(report)); rows = nirs4all.internal.cells(answer.rows);
end
