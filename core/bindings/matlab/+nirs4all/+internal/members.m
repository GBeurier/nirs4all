function pairs = members(value)
%MEMBERS The names and the texts of a dataset in the request of a run.
data = nirs4all.internal.asDataset(value);
beside = [fieldnames(data.beside) struct2cell(data.beside)].'; pairs = [{'dataset', data.record} beside(:).'];
end
