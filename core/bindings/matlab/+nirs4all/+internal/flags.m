function options = flags(what)
%FLAGS The options of a command that computes: the library, and a new run id.
[~, token, extension] = fileparts(tempname());
options = struct('methods_library', nirs4all.internal.library(), ...
    'run_id', ['run:octave:' what ':' regexprep([token extension], '[^A-Za-z0-9_.:-]', '_')]);
end
