function text = datasetText(value)
%DATASETTEXT The record of one dataset, as JSON text.
value = nirs4all.internal.asDataset(value); text = value.record;
end
