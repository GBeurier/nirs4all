function fitted_choices()
% AOM chooses the first derivative for the slope.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
c = jsondecode(fileread(fullfile(here, '..', '..', '..', 'conformance', 'functions', 'choices.json')));
chosen = nirs4all.run({struct('model', c.model)}, nirs4all.dataset(c.X, c.y), 'save_artifacts', false, 'save_charts', false);
choices = nirs4all.results(chosen, 'choices');
assert(numel(choices) == 1);
entries = choices{1}.entries;
assert(isequal(entries.operator_names(:), c.operator_names(:)));
assert(entries.selected_operator_index == c.selected_operator_index);
assert(all(abs(entries.operator_scores(:) - c.operator_scores(:)) < 1e-10));
end
