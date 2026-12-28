classdef Model
    %MODEL What run, retrain and load_model return. Its functions are those of the package: predict, export...
    %   KIND is 'run', 'runs' (several recipes or datasets), 'fit' (a model without folds) or 'multimodal'.
    %   RUN has the seeds, the searches, the notices and the operators; FAILED the recipes that did not run.
    properties (SetAccess = private)
        kind
        run_id = ''
        config = []
        outcome = []
        run = []
        blocks = []
        failed = []
        warnings = {}
        archive = []
        native_json = ''
    end
    properties
        charts = {}
    end
    methods
        function self = Model(kind, answer)
            %MODEL ANSWER is the answer of Core, or the path of the .n4a file of a fit.
            self.kind = kind;
            if strcmp(kind, 'fit'), self.archive = readBytes(answer); return; end
            self.native_json = answer.native_json;
            switch kind
                case 'run'
                    if isfield(answer, 'results')
                        self.run_id = answer.results.manifest.run_id;
                        if isfield(answer.results.manifest, 'run'), self.run = answer.results.manifest.run; end
                    end
                    if isfield(answer, 'config'), self.config = answer.config; end
                    if isfield(answer, 'training_outcome'), self.outcome = answer.training_outcome; end
                    if isfield(answer, 'blocks'), self.blocks = answer.blocks; end
                case 'runs'
                    self.run_id = {}; self.blocks = {};
                    for item = nirs4all.internal.cells(answer.runs)
                        one = item{1};
                        if isfield(one, 'results'), self.run_id{end + 1} = one.results.manifest.run_id; end
                        if isfield(one, 'blocks'), self.blocks{end + 1} = one.blocks; end
                    end
                    self.failed = answer.failed; self.warnings = nirs4all.internal.cells(answer.warnings);
                case 'multimodal'
                    self.config = answer.config;
                    self.outcome = cellfun(@(one) one.model.training_outcome, nirs4all.internal.cells(answer.target_models), 'UniformOutput', false);
            end
        end
        function disp(self)
            switch self.kind
                case 'fit', fprintf('  <model of one fit, without scores>\n');
                case 'multimodal', fprintf('  <model of several sources>\n');
                otherwise
                    if ~isempty(self.blocks), fprintf('  <the data after the steps of a recipe without a model>\n'); return; end
                    fprintf('  <%s of nirs4all: nirs4all.results(result, ''report'') has its scores>\n', self.kind);
                    for row = nirs4all.results(self, 'report')
                        fprintf('  %s\n', nirs4all.internal.reportLine(row{1}));
                    end
            end
        end
    end
end

function bytes = readBytes(path)
file = fopen(path, 'rb'); if file < 0, error('nirs4all:Argument', 'Cannot read %s', path); end
bytes = fread(file, Inf, '*uint8'); fclose(file);
end
