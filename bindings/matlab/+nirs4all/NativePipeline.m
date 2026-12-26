classdef NativePipeline
    %NATIVEPIPELINE Native DAG CV/OOF/refit over a live Methods catalog recipe.
    % JSON Package V2 transport; this product envelope is distinct from .n4a.
    properties (SetAccess=private)
        nativeJson
        config
        outcome
        coreCli
        methodsLibrary
    end
    methods (Access=private)
        function self = NativePipeline(record, nativeJson, cli, library)
            self.nativeJson = nativeJson; self.config = record.config;
            self.outcome = record.training_outcome; self.coreCli = cli; self.methodsLibrary = library;
        end
        function [result, nativeJson] = ask(self, what, X, varargin)
            p = inputParser; addParameter(p, 'sampleIds', {}); addParameter(p, 'metadata', []);
            addParameter(p, 'dataset', []); addParameter(p, 'explain', []);
            addParameter(p, 'methodsLibrary', self.methodsLibrary);
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIBRARY_PATH'); end
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            if ~isempty(options.dataset)
                if ~isempty(X) || ~isempty(options.sampleIds) || ~isempty(options.metadata)
                    error('nirs4all:Pipeline', 'dataset holds the rows, the sample names and the metadata');
                end
                record = ['{"model":' self.nativeJson ',"dataset":' nirs4all.datasetJSON(options.dataset)];
            else
                if isempty(options.sampleIds), options.sampleIds = arrayfun(@(i) sprintf('predict:%d', i), 0:size(X,1)-1, 'UniformOutput', false); end
                record = ['{"model":' self.nativeJson ',"x":' nirs4all.featuresJSON(X) ',"sample_ids":' nirs4all.sampleIdsJSON(options.sampleIds)];
            end
            if ~isempty(options.metadata)
                record = [record ',"metadata":' nirs4all.nativeObjectJSON(options.metadata)];
            end
            if ~isempty(options.explain)
                record = [record ',"options":' nirs4all.nativeObjectJSON(options.explain)];
            end
            record = [record '}'];
            [~, id] = fileparts(tempname());
            [result, nativeJson] = nirs4all.workflowCli(self.coreCli, ['pipeline-' what], record, struct('methods_library', options.methodsLibrary, 'run_id', ['run:matlab:' what ':' id]));
        end
    end
    methods (Static)
        function self = fit(recipe, dataset, varargin)
            %FIT Train a recipe. Without 'sourceId', a recipe in the DAG-ML DSL reads every
            %   source of the dataset. The other recipes read one source, and need its name
            %   when the dataset has several. The struct 'aggregate' (column, method,
            %   exclude_outliers) adds scores by sample to a recipe in the DAG-ML DSL.
            p = inputParser;
            addParameter(p, 'operands', []);
            addParameter(p, 'predictionNames', {});
            addParameter(p, 'scoreData', []); addParameter(p, 'testData', []);
            addParameter(p, 'searchCheckpoint', '');
            addParameter(p, 'nJobs', []); addParameter(p, 'checkpoint', '');
            addParameter(p, 'workspace', '');
            addParameter(p, 'folds', []); addParameter(p, 'aggregate', []);
            addParameter(p, 'sourceId', ''); addParameter(p, 'cli', '');
            addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH'));
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            record = ['{"dataset":' nirs4all.datasetJSON(dataset)];
            if (isstruct(recipe) && isfield(recipe, 'bases')) || ...
                    (ischar(recipe) && isfield(jsondecode(recipe), 'bases'))
                record = [record ',"stack":' nirs4all.nativeObjectJSON(recipe)];
            else
                record = [record ',"pipeline":' nirs4all.nativeRecipeJSON(recipe)];
            end
            if ~isempty(options.operands)
                record = [record ',"operands":' nirs4all.nativeObjectJSON(options.operands)];
            end
            if ~isempty(options.predictionNames)
                record = [record ',"prediction_names":' jsonencode(options.predictionNames)];
            end
            if ~any(strcmp(p.UsingDefaults, 'folds'))
                folds = options.folds;
                if isstruct(folds), folds = num2cell(folds); end % one fold is still a list
                record = [record ',"folds":' jsonencode(folds)];
            end
            if ~isempty(options.scoreData)
                record = [record ',"score_data":' nirs4all.datasetJSON(options.scoreData)];
            end
            if ~isempty(options.testData)
                record = [record ',"test_data":' nirs4all.datasetJSON(options.testData)];
            end
            if ~isempty(options.searchCheckpoint)
                record = [record ',"search_checkpoint":' jsonencode(options.searchCheckpoint)];
            end
            if ~isempty(options.nJobs)
                record = [record ',"n_jobs":' jsonencode(options.nJobs)];
            end
            if ~isempty(options.checkpoint)
                record = [record ',"checkpoint":' jsonencode(options.checkpoint)];
            end
            if ~isempty(options.workspace)
                record = [record ',"workspace":' jsonencode(options.workspace)];
            end
            if ~isempty(options.aggregate)
                record = [record ',"aggregate":' jsonencode(options.aggregate)];
            end
            record = [record '}'];
            [~, id] = fileparts(tempname());
            flags = struct('source_id', options.sourceId, 'methods_library', options.methodsLibrary, 'run_id', ['run:matlab:pipeline:' id]);
            [result, nativeJson, cli] = nirs4all.workflowCli(options.cli, 'pipeline-run', record, flags);
            if isfield(result, 'blocks')
                self = result;
                self.nativeJson = nativeJson;
            else
                self = nirs4all.NativePipeline(result, nativeJson, cli, options.methodsLibrary);
            end
        end
        function self = load(path, varargin)
            p = inputParser; addParameter(p, 'cli', '');
            addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH')); parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            [record, nativeJson, cli] = nirs4all.workflowCli(p.Results.cli, 'pipeline-load', fileread(path), struct());
            self = nirs4all.NativePipeline(record, nativeJson, cli, options.methodsLibrary);
        end
    end
    methods
        function [result, nativeJson] = predict(self, X, varargin)
            %PREDICT Predict new rows. The option 'metadata' gives the columns that a
            %   branch by metadata reads: a struct with one cell array of text for each column.
            %   The option 'dataset' gives the rows with their sources, names and metadata,
            %   with [] for X. A model that reads several sources needs it.
            [result, nativeJson] = self.ask('predict', X, varargin{:});
        end
        function [result, nativeJson] = explain(self, X, varargin)
            %EXPLAIN Give the SHAP values of the predictions, as a nirs4all.explanation.v1 record.
            %   The rows are given as for predict. The option 'explain' is a struct with
            %   method, baseline, group_width and the other options of the explanation.
            [result, nativeJson] = self.ask('explain', X, varargin{:});
        end
        function path = export(self, path)
            %EXPORT Write the model as a .n4a file, or as its JSON record in a .json file.
            %   PATH is the written file: a name without a suffix gets '.n4a'.
            result = nirs4all.workflowCli(self.coreCli, 'pipeline-export', self.nativeJson, struct('destination', path));
            path = result.path;
        end
        function bytes = exportAffine(self)
            %EXPORTAFFINE Export eligible scalar stacks as native N4MM bytes.
            result = nirs4all.workflowCli(self.coreCli, 'stack-export-affine', self.nativeJson, ...
                struct('methods_library', self.methodsLibrary));
            bytes = uint8(result.n4mm);
        end
        function model = retrain(self, dataset, varargin)
            p = inputParser;
            addParameter(p, 'operands', []);
            addParameter(p, 'methodsLibrary', self.methodsLibrary);
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIBRARY_PATH'); end
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            record = ['{"model":' self.nativeJson ',"dataset":' nirs4all.datasetJSON(dataset)];
            if ~isempty(options.operands)
                record = [record ',"operands":' nirs4all.nativeObjectJSON(options.operands)];
            end
            record = [record '}'];
            [~, id] = fileparts(tempname());
            [result, nativeJson, cli] = nirs4all.workflowCli(self.coreCli, 'pipeline-retrain', record, ...
                struct('methods_library', options.methodsLibrary, 'run_id', ['run:matlab:retrain:' id]));
            model = nirs4all.NativePipeline(result, nativeJson, cli, options.methodsLibrary);
        end
    end
end
