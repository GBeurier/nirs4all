classdef FittedModel
    %FITTEDMODEL A model of one fit: the steps and the last model, without folds and scores.
    %   transfer makes it and loadModel reads it. ARCHIVE holds the bytes of its .n4a file.
    properties (SetAccess=private)
        archive
        coreCli
        methodsLibrary
    end
    methods
        function self = FittedModel(path, cli, library)
            file = fopen(path, 'rb');
            if file < 0, error('nirs4all:Pipeline', 'Cannot read %s', path); end
            self.archive = fread(file, Inf, '*uint8'); fclose(file);
            self.coreCli = cli; self.methodsLibrary = library;
        end
        function [result, nativeJson] = predict(self, X, varargin)
            %PREDICT Predict new rows, given as for the predict of NativePipeline.
            p = inputParser(); addParameter(p, 'sampleIds', {}); addParameter(p, 'metadata', []);
            addParameter(p, 'dataset', []); parse(p, varargin{:});
            [names, texts] = nirs4all.rowsJSON(X, p.Results); members = [names; texts];
            path = [tempname() '.n4a']; self.export(path); cleanup = onCleanup(@() delete(path)); %#ok<NASGU>
            [result, nativeJson] = nirs4all.workflowCli(self.coreCli, 'model-predict', nirs4all.requestJSON(members{:}), ...
                struct('archive', path, 'methods_library', self.methodsLibrary, 'run_id', nirs4all.temporaryRunId('run:matlab:predict:')));
            nirs4all.showWarnings(result);
        end
        function path = export(self, path)
            %EXPORT Write the .n4a file, which every language reads.
            file = fopen(path, 'wb');
            if file < 0, error('nirs4all:Pipeline', 'Cannot write %s', path); end
            count = fwrite(file, self.archive, 'uint8');
            if fclose(file) ~= 0 || count < numel(self.archive), error('nirs4all:Pipeline', 'Cannot write %s', path); end
        end
        function model = retrain(self, dataset, varargin)
            %RETRAIN Fit every step again on DATASET.
            model = nirs4all.retrainModel(self, dataset, 'full', [], varargin{:});
        end
    end
end
