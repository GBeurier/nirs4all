function variants = generate(choices, varargin)
%GENERATE Combine named lists of choices, preserving array values.
o = nirs4all.internal.options(struct('strategy', 'cartesian', 'constraints', struct(), 'count', [], 'random_state', 0, 'max_variants', 10000), varargin);
o.choices = choices;
if isempty(o.count), o = rmfield(o, 'count'); end
answer = nirs4all.command('generate', struct(), o);
variants = answer.variants;
end
