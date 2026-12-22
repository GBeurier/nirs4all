classdef NativeMultimodal
    %NATIVEMULTIMODAL Native DAG CV/OOF/refit over a live Methods catalog recipe.
    % JSON Package V2 transport; this product envelope is distinct from .n4a.
    % fit, predict and retrain accept an optional 'runId'. The second output
    % of predict preserves the original JSON for lossless exchange.
    properties (SetAccess=private)
        nativeJson
        config
        outcomes
        coreCli
        methodsLibrary
    end
    methods (Access=private)
        function self = NativeMultimodal(record, nativeJson, cli, library)
            self.nativeJson = nativeJson; self.config = record.config;
            self.outcomes = arrayfun(@(entry) entry.model.training_outcome, record.target_models, 'UniformOutput', false); self.coreCli = cli; self.methodsLibrary = library;
        end
    end
    methods (Static)
        function self = fit(recipe, sourcePolicies, dataset, varargin)
            p = inputParser;
            addParameter(p, 'cli', '');
            addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH'));
            addParameter(p, 'runId', nirs4all.temporaryRunId('run:matlab:pipeline:'));
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            if ~iscell(sourcePolicies), sourcePolicies = arrayfun(@(policy) policy, sourcePolicies, 'UniformOutput', false); end
            record = ['{"dataset":' nirs4all.datasetJSON(dataset) ',"pipeline":' nirs4all.nativeRecipeJSON(recipe) ',"source_policies":' nirs4all.nativeJSON(sourcePolicies, true) '}'];
            flags = struct('methods_library', options.methodsLibrary, 'run_id', options.runId);
            [result, nativeJson, cli] = nirs4all.workflowCli(options.cli, 'native-multimodal-run', record, flags);
            self = nirs4all.NativeMultimodal(result, nativeJson, cli, options.methodsLibrary);
        end
        function self = load(path, varargin)
            p = inputParser; addParameter(p, 'cli', '');
            addParameter(p, 'methodsLibrary', getenv('N4M_LIBRARY_PATH')); parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            [result, nativeJson, cli] = nirs4all.workflowCli(p.Results.cli, 'native-multimodal-load', fileread(path), struct());
            self = nirs4all.NativeMultimodal(result, nativeJson, cli, options.methodsLibrary);
        end
    end
    methods
        function [result, nativeJson] = predict(self, dataset, varargin)
            p = inputParser;
            addParameter(p, 'methodsLibrary', self.methodsLibrary);
            addParameter(p, 'runId', nirs4all.temporaryRunId('run:matlab:predict:'));
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIBRARY_PATH'); end
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            record = ['{"model":' self.nativeJson ',"dataset":' nirs4all.datasetJSON(dataset) '}'];
            [result, nativeJson] = nirs4all.workflowCli(self.coreCli, 'native-multimodal-predict', record, ...
                struct('methods_library', options.methodsLibrary, 'run_id', options.runId));
        end
        function path = export(self, path)
            nirs4all.workflowCli(self.coreCli, 'native-multimodal-export', self.nativeJson, struct('destination', path));
        end
        function model = retrain(self, dataset, varargin)
            p = inputParser;
            addParameter(p, 'methodsLibrary', self.methodsLibrary);
            addParameter(p, 'runId', nirs4all.temporaryRunId('run:matlab:retrain:'));
            parse(p, varargin{:}); options = p.Results;
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIBRARY_PATH'); end
            if isempty(options.methodsLibrary), options.methodsLibrary = getenv('N4M_LIB_PATH'); end
            record = ['{"model":' self.nativeJson ',"dataset":' nirs4all.datasetJSON(dataset) '}'];
            [result, nativeJson, cli] = nirs4all.workflowCli(self.coreCli, 'native-multimodal-retrain', record, ...
                struct('methods_library', options.methodsLibrary, 'run_id', options.runId));
            model = nirs4all.NativeMultimodal(result, nativeJson, cli, options.methodsLibrary);
        end
    end
end
