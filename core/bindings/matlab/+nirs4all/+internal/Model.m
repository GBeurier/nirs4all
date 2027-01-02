classdef Model
    %MODEL One model of Results, or the one in a file that nirs4all.load_model opened.
    %   Its properties say what it is. score, scores, folds and predictions ask its results. predict, transform,
    %   explain, retrain, calibrate, robustness, export and export_model need its refit on all the training rows.
    %
    %   Example:
    %     best = result.best;
    %     best.name, best.params
    %     best.score('test.rmse')
    %     best.predict(X).predicted
    properties (SetAccess = private)
        id = ''
        name = ''
        operator = ''
        preprocessings = ''
        steps = {}
        branch = []
        source = []
        group = []
        params = []
        refit_params = []
        choices = []
        dataset = ''
        run = ''
        recipe_id = ''
        task = ''
        role = ''
        input_of = {}
        targets = {}
        refitted = []
        chosen = []
        selected_by = ''
        metric = ''
        state = ''
        error = ''
        seconds = []
        n_features = []
        n_train = []
        n_excluded = []
        seed = []
        search = []
        classes = {}
    end
    properties (Dependent, SetAccess = private)
        inputs   % the base models of a stack
    end
    properties (Hidden, SetAccess = private)
        results
        scoring = {}   % the operations that say how its scores are counted
        bases = {}     % the ids of its inputs
    end
    methods
        function self = Model(results, described, scoring)
            %MODEL The model that the JSON record DESCRIBED says, of RESULTS.
            self.results = results; self.scoring = scoring; record = nirs4all.internal.decode(described);
            for name = setdiff(fieldnames(record).', {'inputs'})
                if isprop(self, name{1}), self.(name{1}) = record.(name{1}); end
            end
            for name = {'steps', 'targets', 'input_of', 'classes'}, self.(name{1}) = nirs4all.internal.cells(self.(name{1})); end
            if isfield(record, 'inputs'), self.bases = nirs4all.internal.cells(record.inputs); end
            own = cellfun(@(target) nirs4all.internal.cells(target.classes), self.targets, 'UniformOutput', false);
            if numel(own) == 1, self.classes = own{1}; elseif ~all(cellfun(@isempty, own)), self.classes = own; end
        end
        function models = get.inputs(self)
            models = nirs4all.internal.Models(self.results, {nirs4all.internal.object('op', '"get"', 'models', nirs4all.internal.list(self.bases))});
        end

        function value = score(self, varargin)
            %SCORE One score, as score('test.rmse'). Without a name, the score that chose the model.
            %   The name of a metric alone, as 'rmse', is that of the option partition. A metric of yours is a
            %   function of the measured and the predicted values, or an object with a method score. It reads a class
            %   as its number, from 0 in the order of classes.
            value = nirs4all.internal.scoreOf(self.results, self.select(), '', 'score', nirs4all.internal.given({'score', 'partition'}, varargin));
        end
        function rows = scores(self, varargin)
            %SCORES All the scores of the model. each adds a line for each 'target', 'class' or 'fold'.
            rows = self.asked('scores', {'each'}, varargin);
        end
        function found = predictions(self, varargin)
            %PREDICTIONS Its predictions. Options: partition, one or several of 'cv', 'validation', 'test' and 'train', by
            %   default the rows that chose the model, and predictor: 'refit', 'average', 'weighted_average' or a fold.
            o = nirs4all.internal.given({'partition', 'predictor'}, varargin);
            found = nirs4all.internal.Predictions(self.results, self.select(), o);
        end
        function rows = folds(self), rows = self.asked('folds', {}, {}); end
        function rows = timings(self), rows = self.asked('timings', {}, {}); end
        function made = report(self, varargin)
            %REPORT Two tables: scores, the line of this model in the usual table of a calibration, and partitions, its
            %   scores and the measured values of each partition. vocabulary is 'nirs' or 'ml'.
            found = self.results.ask(self.select(), nirs4all.internal.request('what', 'report', nirs4all.internal.given({'vocabulary'}, varargin))).tables;
            tables = arrayfun(@(one) {nirs4all.internal.native(one.names, one.columns)}, found); made = struct('scores', tables(1), 'partitions', tables(2));
        end
        function self = score_on(self, varargin)
            %SCORE_ON The same model with scores counted by unit, 'scan' or 'sample', or on one target or output.
            self.scoring{end + 1} = nirs4all.internal.request('op', 'score_on', nirs4all.internal.given({'unit', 'target', 'output'}, varargin));
        end
        function self = average_scans(self, varargin)
            %AVERAGE_SCANS The same model with the scans of each sample joined before the scores, as in Models.
            self.scoring{end + 1} = nirs4all.internal.averaging(varargin);
        end
        function drawn = chart(self, name, varargin)
            %CHART The description of a chart of this model. With file, a .svg or .png, the chart is in this file.
            drawn = nirs4all.internal.chartOf(self.results, self.select(), '', name, varargin);
        end
        function said = text(self)
            %TEXT What a person reads first.
            said = self.results.ask(self.select(), nirs4all.internal.request('what', 'text')).text;
        end

        function found = predict(self, data, varargin), found = nirs4all.predict(self, data, varargin{:}); end
        function tables = transform(self, data, varargin), tables = nirs4all.transform(self, data, varargin{:}); end
        function explained = explain(self, data, varargin), explained = nirs4all.explain(self, data, varargin{:}); end
        function made = retrain(self, data, varargin), made = nirs4all.retrain(self, data, varargin{:}); end
        function calibration = calibrate(self, data, varargin), calibration = nirs4all.calibrate(self, data, varargin{:}); end
        function report = robustness(self, data, varargin), report = nirs4all.robustness(self, data, varargin{:}); end
        function path = export(self, path, varargin), path = nirs4all.export(self, path, varargin{:}); end
        function path = export_model(self, path, varargin)
            %EXPORT_MODEL Write the fitted model alone, without the steps before it, in the format of its library.
            %   A model of a function of Octave goes in a .mat file, whose variable fitted is what its function fit
            %   returned. fold names the model of one fold, which run keeps with keep_models, 'all'.
            path = nirs4all.internal.exportModel(self, path, varargin);
        end
        function disp(self)
            if isempty(self.id), fprintf('  <model %s, without its results>\n', self.name); return; end
            fprintf('%s\n', self.text());
        end
    end
    methods (Hidden)
        function [options, kept] = place(self)
            %PLACE The options that name this model for a command of Core, as Results.place.
            if isempty(self.id), [options, kept] = self.results.place(); else, [options, kept] = self.results.place(self.id); end
        end
        function select = select(self)
            select = [{nirs4all.internal.object('op', '"get"', 'models', nirs4all.internal.list({self.id}))} self.scoring];
        end
    end
    methods (Access = private)
        function rows = asked(self, what, known, values)
            rows = self.results.table(self.select(), nirs4all.internal.request('what', what, nirs4all.internal.given(known, values)));
        end
    end
end
