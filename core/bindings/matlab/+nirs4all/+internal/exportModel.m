function path = exportModel(model, path, given)
%EXPORTMODEL Write the fitted model alone, in the format of its library.
%   That of a function of Octave is a .mat file, whose variable fitted is what the function fit returned.
o = nirs4all.internal.given({'fold'}, given); own = nirs4all.internal.Folder(); [options, kept] = model.place(); %#ok<ASGLU>
options.destination = own.at('model'); if isfield(o, 'fold'), options.fold = o.fold; end
nirs4all.internal.call('export_model', options);
bytes = nirs4all.internal.readBytes(options.destination); octave = strncmp(char(bytes(1:min(8, end))), 'Octave-1', 8);
path = nirs4all.internal.fullPath(path); [~, ~, suffix] = fileparts(path);
if octave ~= strcmpi(suffix, '.mat')
    if octave, error('nirs4all:Argument', 'This is the model of a function of Octave: write it in a .mat file'); end
    error('nirs4all:Argument', 'A .mat file is for the model of a function of Octave: give the suffix of the library of this model');
end
if ~octave, nirs4all.internal.writeBytes(path, bytes); return; end
held = load('-binary', options.destination, 'model'); fitted = held.model.state; save('-v7', path, 'fitted');
end
