classdef Results < handle
    %RESULTS The answer of nirs4all.run, or what nirs4all.open_results and workspace.results give.
    %   models has all the models and best the one that the run chose. runs, datasets, failures, searches, choices
    %   and fold_samples are tables: structs with one field for each column in Octave, and tables in MATLAB.
    %   predict, transform, explain, retrain, calibrate, robustness, export and export_model use the model that best
    %   predicts with. A recipe without a model has transformed: a cell array with the tables after its steps.
    %
    %   Example:
    %     result = nirs4all.run(recipe, struct('X', X, 'y', y));
    %     result.best.score('cv.rmse')
    %     result.models.top(5).table()
    properties (Dependent, SetAccess = private)
        models
        best
        runs
        datasets
        failures
        searches
        choices
        fold_samples
        warnings
        notices
        random_state
        transformed
    end
    properties (Hidden, SetAccess = private)
        folders = {}      % the folders or the files that hold the results
        kept = {}         % the temporary folders among them
        stored = []       % in place of the folders, what a workspace keeps: path, and as JSON filter (of its
                          % runs), saved (the name of predictions) and pins (the state that the user saw)
        rows = []         % the answer of a recipe without a model
        pictures = {}     % the files of the chart steps
    end
    properties (Access = private)
        known             % the answers that do not change, by their question
        told = {}         % the notes that the user has seen
    end
    methods
        function self = Results(folders, kept, varargin)
            %RESULTS The results in FOLDERS. The pairs after them are the hidden properties.
            self.folders = folders; self.kept = kept; self.known = containers.Map();
            for i = 1:2:numel(varargin), self.(varargin{i}) = varargin{i + 1}; end
        end

        function models = get.models(self), models = nirs4all.internal.Models(self, {}); end
        function best = get.best(self)
            found = nirs4all.internal.parts(nirs4all.internal.member(self.recall({}, 'best').record, 'models'));
            best = nirs4all.internal.Model(self, found{1}, {});
        end
        function rows = get.runs(self), rows = self.listed('runs'); end
        function rows = get.datasets(self), rows = self.listed('datasets'); end
        function rows = get.failures(self), rows = self.listed('failures'); end
        function rows = get.searches(self), rows = self.listed('searches'); end
        function rows = get.choices(self), rows = self.listed('choices'); end
        function rows = get.fold_samples(self), rows = self.listed('fold_samples'); end
        function texts = get.warnings(self), texts = nirs4all.internal.cells(self.fact('warnings')); end
        function texts = get.notices(self)
            texts = [nirs4all.internal.cells(self.fact('notices')) cellfun(@(path) ['The chart is in ' path], self.pictures, 'UniformOutput', false)];
        end
        function seed = get.random_state(self)
            % Predictions alone have none.
            if isempty(self.rows), one = nirs4all.internal.cells(self.fact('runs')); drawn = one{1}.random_state;
            else, one = self.recipes(); drawn = one{1}.config.pipeline.generation; end
            seed = []; if isfield(drawn, 'seed'), seed = drawn.seed; end
        end
        function tables = get.transformed(self)
            tables = []; if isempty(self.rows), return; end
            tables = cellfun(@(one) nirs4all.internal.cells(one.blocks), self.recipes(), 'UniformOutput', false);
            if numel(tables) == 1, tables = tables{1}; end
        end

        function made = join(self, others)
            %JOIN One Results from this one and OTHERS, a Results or a cell array of them.
            if ~iscell(others), others = {others}; end
            folders = self.places(); kept = self.kept;
            for one = others(:).', folders = [folders one{1}.places()]; kept = [kept one{1}.kept]; end %#ok<AGROW>
            made = nirs4all.internal.Results(unique(folders, 'stable'), kept);
        end
        function made = add(self, predictions, varargin)
            %ADD New Results with the predictions of another program beside the run.
            %   PREDICTIONS is what nirs4all.predictions returned. Options: name, partition, dataset, and scores,
            %   the published scores of a model without predictions, as {'test.rmse', 0.31}: PREDICTIONS is then [].
            said = nirs4all.internal.given({'name', 'partition', 'dataset', 'scores'}, varargin);
            if isfield(said, 'scores'), pairs = nirs4all.internal.conditions({'scores', said.scores}); said = rmfield(said, 'scores'); else, pairs = {}; end
            for name = fieldnames(said).', pairs = [pairs {name{1}, jsonencode(said.(name{1}))}]; end %#ok<AGROW>
            if isempty(predictions)
                given = nirs4all.internal.writeFrame(nirs4all.internal.object(pairs{:}), {}, {});
                predictions = nirs4all.internal.Predictions(nirs4all.internal.made('predictions', given));
            end
            folders = self.places();
            added = nirs4all.internal.made('add_predictions', nirs4all.internal.object('results', nirs4all.internal.list(folders), ...
                'predictions', jsonencode(predictions.folder()), 'said', nirs4all.internal.object(pairs{:})));
            made = nirs4all.internal.Results([folders added.folders], [self.kept added.kept]);
        end
        function checked = validate(self, varargin)
            %VALIDATE Check the predictions. Options: threshold, the share of missing predictions that is accepted,
            %   and raise_on_failure, true for an error when a check fails.
            o = nirs4all.internal.given({'threshold', 'raise_on_failure'}, varargin);
            raise = isfield(o, 'raise_on_failure') && o.raise_on_failure; if isfield(o, 'raise_on_failure'), o = rmfield(o, 'raise_on_failure'); end
            checked = nirs4all.internal.decode(self.ask({}, nirs4all.internal.request('what', 'validate', o)).record);
            checked.checks = nirs4all.internal.cells(checked.checks);
            if raise && ~checked.valid
                failed = checked.checks(cellfun(@(one) ~one.valid, checked.checks));
                error('nirs4all:Core', '%s', strjoin(cellfun(@(one) one.message, failed, 'UniformOutput', false), newline));
            end
        end
        function said = text(self)
            %TEXT What a person reads first.
            said = self.ask({}, nirs4all.internal.request('what', 'text')).text;
        end
        function path = save(self, path)
            %SAVE Write the results and the models in a new folder, or in one file with the suffix .zip.
            %   nirs4all.open_results reads both. With the suffix .html it is a page to read.
            path = nirs4all.internal.fullPath(path); self.written(path);
        end
        function close(self)
            %CLOSE Let the temporary folder go. Predictions and models of these results cannot be asked any more.
            self.folders = {}; self.kept = {}; self.stored = []; self.known = containers.Map();
        end

        function found = predict(self, data, varargin), found = nirs4all.predict(self, data, varargin{:}); end
        function tables = transform(self, data, varargin), tables = nirs4all.transform(self, data, varargin{:}); end
        function explained = explain(self, data, varargin), explained = nirs4all.explain(self, data, varargin{:}); end
        function made = retrain(self, data, varargin), made = nirs4all.retrain(self, data, varargin{:}); end
        function calibration = calibrate(self, data, varargin), calibration = nirs4all.calibrate(self, data, varargin{:}); end
        function report = robustness(self, data, varargin), report = nirs4all.robustness(self, data, varargin{:}); end
        function path = export(self, path, varargin), path = nirs4all.export(self, path, varargin{:}); end
        function path = export_model(self, path, varargin)
            %EXPORT_MODEL Write the fitted model alone, as Model.export_model does.
            path = nirs4all.internal.exportModel(self, path, varargin);
        end
        function disp(self)
            if ~isempty(self.rows), fprintf('  <the data after the steps of a recipe without a model>\n'); return; end
            fprintf('%s\n', self.text());
        end
    end
    methods (Hidden)
        function answer = ask(self, select, asked, predictions)
            %ASK The answer of Core to a question. SELECT has the operations of a selection, ASKED the question
            %   and PREDICTIONS the rows that it is about, as JSON.
            if nargin < 4, predictions = ''; end
            question = nirs4all.internal.object('select', ['[' strjoin(select, ',') ']'], 'predictions', predictions, 'ask', asked);
            if isempty(self.stored), from = {'results', nirs4all.internal.list(self.places())};
            else, from = {'workspace', jsonencode(self.stored.path), 'filter', self.stored.filter, 'saved_predictions', self.stored.saved, 'pins', self.stored.pins}; end
            answer = nirs4all.internal.call('ask', struct('methods_library', nirs4all.internal.library(false)), nirs4all.internal.object(from{:}, 'question', question));
            notes = [{} answer.tables.notes];
            fresh = notes(~ismember(notes, self.told));
            for i = 1:numel(fresh), warning('nirs4all:Core', '%s', fresh{i}); end
            self.told = [self.told notes];
        end
        function answer = recall(self, select, name)
            %RECALL The answer to a question about the models, which is asked once.
            key = strjoin([select {name}], ' ');
            if ~isKey(self.known, key), self.known(key) = self.ask(select, nirs4all.internal.request('what', name)); end
            answer = self.known(key);
        end
        function [rows, notes] = table(self, select, asked, predictions)
            %TABLE The table that answers a question, and its notes.
            if nargin < 4, predictions = ''; end
            found = self.ask(select, asked, predictions).tables;
            rows = nirs4all.internal.native(found(1).names, found(1).columns); notes = found(1).notes;
        end
        function folders = places(self)
            %PLACES The folders of the results. A workspace writes those of its runs once.
            if ~isempty(self.stored)
                if ~isempty(self.stored.saved), error('nirs4all:Argument', 'This needs a folder of predictions, and a workspace keeps these ones'); end
                kept = nirs4all.internal.Folder(); mkdir(kept.at('runs')); runs = self.runs; folders = {};
                for id = runs.run(:).'
                    folders{end + 1} = kept.at(fullfile('runs', sprintf('%d', numel(folders)))); %#ok<AGROW>
                    self.operation('export_run', 'run', jsonencode(id{1}), 'destination', jsonencode(folders{end}));
                end
                self.folders = folders; self.kept = {kept}; self.stored = [];
            end
            if isempty(self.folders)
                if isempty(self.rows), error('nirs4all:Argument', 'These results are closed'); end
                error('nirs4all:Argument', 'This recipe has no model: its data are in transformed');
            end
            folders = self.folders;
        end
        function [options, kept] = place(self, id, run)
            %PLACE The options that name a model for a command of Core: the one that best predicts with, or the
            %   model ID of RUN. KEPT is the temporary folder of the model of a workspace.
            kept = [];
            if isempty(self.stored)
                folders = self.places();
                if numel(folders) > 1
                    kept = nirs4all.internal.Folder(); self.written(kept.at('results')); folders = {kept.at('results')};
                end
                options.archive = folders{1}; if nargin > 1, options.model = id; end
                return
            end
            if nargin < 2
                found = nirs4all.internal.decode(self.recall({}, 'best').record); id = found.effective; run = found.models(1).run;
                if ~isempty(id), run = self.models.get(id).run; end
            end
            kept = nirs4all.internal.Folder(); options.archive = kept.at('model.n4a');
            self.operation('export_model', 'run', jsonencode(run), 'model', nirs4all.internal.optional(id, @jsonencode), ...
                'contents', '"all"', 'destination', jsonencode(options.archive));
        end
    end
    methods (Access = private)
        function rows = listed(self, name), rows = self.table({}, nirs4all.internal.request('what', name)); end
        function value = fact(self, name)
            if isempty(self.rows), facts = nirs4all.internal.decode(self.recall({}, 'facts').record); value = facts.(name); return; end
            value = {};
            for one = [{self.rows} self.recipes()]
                if isfield(one{1}, name), value = [value nirs4all.internal.cells(one{1}.(name))]; end %#ok<AGROW>
            end
            value = unique(value, 'stable');
        end
        function found = recipes(self)
            found = {self.rows}; if isfield(self.rows, 'runs'), found = nirs4all.internal.cells(self.rows.runs); end
        end
        function written(self, path)
            nirs4all.internal.call('save', struct('destination', path), nirs4all.internal.object('results', nirs4all.internal.list(self.places())));
        end
        function operation(self, name, varargin)
            nirs4all.internal.call('workspace', struct('workspace', self.stored.path), nirs4all.internal.object( ...
                'schema', '"nirs4all.native-workspace.v1"', 'read_only', 'true', 'at_revision', nirs4all.internal.member(self.stored.pins, 'at_revision'), ...
                'expected_workspace_id', nirs4all.internal.member(self.stored.pins, 'expected_workspace_id'), ...
                'operation', nirs4all.internal.object('name', jsonencode(name), varargin{:})));
        end
    end
end
