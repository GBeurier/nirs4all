function text = scenarioList(scenarios)
%SCENARIOLIST JSON list of scenarios: a struct, a struct array, a cell array or JSON text.
if ischar(scenarios), text = scenarios; return; end
if isstruct(scenarios), scenarios = num2cell(scenarios(:).'); end
text = nirs4all.internal.toJSON(scenarios);
end
