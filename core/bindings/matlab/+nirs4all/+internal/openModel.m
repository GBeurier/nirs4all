function model = openModel(path, kept)
%OPENMODEL The model of a file, with its scores when the file holds them. KEPT is the temporary folder of this file.
facts = nirs4all.internal.call('load_model', struct('archive', path)); results = nirs4all.internal.Results({path}, kept); described = '{}';
if isfield(facts, 'id'), model = results.models.get(facts.id); return; end
if isfield(facts, 'name')
    classes = nirs4all.internal.member(facts.native_json, 'class_names');
    described = nirs4all.internal.object('name', jsonencode(facts.name), 'classes', classes);
end
model = nirs4all.internal.Model(results, described, {});
end
