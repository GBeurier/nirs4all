function fitted_choices()
% AOM chooses the first derivative for the slope.
here = fileparts(mfilename('fullpath')); addpath(fileparts(here));
c = jsondecode(fileread(fullfile(here, '..', '..', '..', 'conformance', 'functions', 'choices.json')));
chosen = nirs4all.run({struct('model', c.model)}, nirs4all.dataset(c.X, c.y), 'save_artifacts', false, 'save_charts', false);
choices = chosen.choices; assert(numel(unique(choices.method)) == 1);
text = @(name) choices.value{strcmp(choices.entry, name)}; entry = @(name) jsondecode(text(name));
assert(strcmp(text('operator_names'), ['[' strjoin(c.operator_names(:).', ', ') ']']));
assert(entry('selected_operator_index') == c.selected_operator_index);
assert(all(abs(entry('operator_scores')(:) - c.operator_scores(:)) < 1e-10));
end
