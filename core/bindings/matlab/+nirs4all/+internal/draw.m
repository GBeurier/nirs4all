function pictures = draw(answerText, workspace)
%DRAW Draw the chart steps of a run in charts/ of its workspace.
pictures = {}; charts = nirs4all.internal.member(answerText, 'charts');
if isempty(charts) || strcmp(charts, '[]'), return; end
manifest = nirs4all.internal.member(nirs4all.internal.member(answerText, 'results'), 'manifest'); id = jsondecode(nirs4all.internal.member(manifest, 'run_id'));
folder = fullfile(workspace, 'charts', strrep(id, ':', '-')); mkdir(folder);
steps = nirs4all.internal.parts(charts);
for i = 1:numel(steps)
    path = fullfile(folder, sprintf('%02d_%s.png', i, jsondecode(nirs4all.internal.member(steps{i}, 'keyword'))));
    try
        pictures{end+1} = nirs4all.internal.call('chart', struct('destination', path), nirs4all.internal.member(steps{i}, 'description')); %#ok<AGROW>
    catch failure
        warning('nirs4all:Chart', 'Cannot draw %s: %s', path, failure.message);
    end
end
end
