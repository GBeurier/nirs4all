classdef Predictions < handle
    %PREDICTIONS Predicted and measured values of samples: of the models of a run, of nirs4all.predict, or of another
    %   program with nirs4all.predictions.
    %   Each row has one line in sample_ids, predicted and the other properties. measured, predicted and residuals have
    %   one column for each target, and probabilities one for each of classes. What the rows do not have is empty.
    %   intervals, class_sets, unpredicted and metadata are tables.
    %
    %   Example:
    %     found = nirs4all.predict(result, struct('X', X, 'y', y));
    %     found.predicted
    %     found.score('rmse')
    %     found.filter('metadata', struct('site', 'A')).table()
    properties (Dependent, SetAccess = private)
        sample_ids
        scan_ids
        measured
        predicted
        residuals
        probabilities
        classes
        targets
        model
        partition
        fold
        group
        repetition
        positions
        n_scans
        n_excluded
        metadata
        intervals
        class_sets
        unpredicted
        warnings
    end
    properties (Hidden, SetAccess = private)
        results
        select = {}         % the operations that choose the models, as JSON
        alone = false       % the results hold nothing else
        rows = {}           % pairs: partition, predictor and filter, as JSON
        calibration = ''    % the JSON of the calibration that made the intervals
    end
    properties (Access = private)
        held = []           % the answer with the rows, which is asked once
        own = []            % these rows alone, in a folder
    end
    methods
        function self = Predictions(results, select, o)
            %PREDICTIONS The rows of the models SELECT of RESULTS. O has partition and predictor. RESULTS alone are the
            %   predictions of one model.
            self.results = results; self.alone = nargin < 2;
            if self.alone, return; end
            self.select = select;
            for name = fieldnames(o).', self.rows = [self.rows {name{1}, nirs4all.internal.toJSON(o.(name{1}))}]; end
        end

        function values = get.sample_ids(self), values = self.column('sample_ids'); end
        function values = get.scan_ids(self), values = self.column('scan_ids'); end
        function values = get.measured(self), values = self.matrix('measured'); end
        function values = get.predicted(self), values = self.matrix('predicted'); end
        function values = get.residuals(self), values = self.matrix('residual'); end
        function values = get.probabilities(self), values = self.matrix('probability'); end
        function values = get.classes(self), values = nirs4all.internal.cells(self.fact('classes')); end
        function values = get.targets(self), values = nirs4all.internal.cells(self.fact('targets')); end
        function values = get.model(self), values = self.either('model'); end
        function values = get.partition(self), values = self.either('partition'); end
        function values = get.fold(self), values = self.column('fold'); end
        function values = get.group(self), values = self.column('group'); end
        function values = get.repetition(self), values = self.column('repetition'); end
        function values = get.positions(self), values = self.column('positions'); end
        function values = get.n_scans(self), values = self.column('n_scans'); end
        function values = get.n_excluded(self), values = self.column('n_excluded'); end
        function found = get.metadata(self)
            [columns, names] = self.named('metadata'); found = nirs4all.internal.native(names, columns);
        end
        function found = get.intervals(self)
            % A column is lower.0.9, or lower.0.9.protein with several targets.
            [lower, names] = self.named('lower'); upper = self.named('upper'); ids = self.sample_ids; n = numel(ids);
            targets = cellfun(@(one) one.name, self.targets, 'UniformOutput', false); own = repmat(targets(1:min(1, end)), size(names)); levels = names;
            if numel(targets) > 1
                for i = 1:numel(names)
                    ends = cellfun(@(target) numel(names{i}) > numel(target) && strcmp(names{i}(end - numel(target):end), ['.' target]), targets);
                    [~, longest] = max(ends .* cellfun(@numel, targets)); own{i} = targets{longest};
                    levels{i} = names{i}(1:end - numel(own{i}) - 1);
                end
            end
            each = @(values) reshape(repmat(values(:).', n, 1), [], 1);
            found = nirs4all.internal.native({'sample_ids', 'target', 'coverage', 'lower', 'upper'}, ...
                {repmat(ids, numel(names), 1), each(own), each(str2double(levels)), vertcat(zeros(0, 1), lower{:}), vertcat(zeros(0, 1), upper{:})});
        end
        function found = get.class_sets(self)
            ids = cell(0, 1); levels = zeros(0, 1); classes = cell(0, 1); own = self.sample_ids;
            for level = nirs4all.internal.cells(self.fact('class_sets'))
                sets = cellfun(@nirs4all.internal.cells, nirs4all.internal.cells(level{1}.sets), 'UniformOutput', false);
                line = arrayfun(@(i) repmat(i, 1, numel(sets{i})), 1:numel(sets), 'UniformOutput', false); line = [line{:}]; sets = [sets{:}];
                ids = [ids; own(line(:))]; levels = [levels; repmat(level{1}.coverage, numel(line), 1)]; classes = [classes; sets(:)]; %#ok<AGROW>
            end
            found = nirs4all.internal.native({'sample_ids', 'coverage', 'class'}, {ids, levels, classes});
        end
        function found = get.unpredicted(self)
            found = nirs4all.internal.listed(nirs4all.internal.member(self.answer().record, 'unpredicted'), {'sample_id', 'reason'});
        end
        function texts = get.warnings(self)
            texts = nirs4all.internal.cells(self.fact('not_independent')); if self.alone, texts = [self.results.warnings texts]; end
        end

        function made = filter(self, varargin)
            %FILTER Keep the rows with these values of sample_ids, fold, group or metadata, as
            %   filter('sample_ids', {'a', 'b'}) or filter('metadata', struct('site', 'A')).
            pairs = nirs4all.internal.conditions(varargin); asked = {};
            for i = 1:2:numel(pairs)
                if ~strcmp(pairs{i}, 'metadata'), asked = [asked pairs(i:i + 1)]; continue; end %#ok<AGROW>
                [texts, names] = nirs4all.internal.parts(pairs{i + 1});
                own = [strcat('metadata.', names); texts]; asked = [asked own(:).']; %#ok<AGROW>
            end
            before = nirs4all.internal.member(nirs4all.internal.object(self.rows{:}), 'filter');
            if ~isempty(before)
                [texts, names] = nirs4all.internal.parts(before); again = intersect(names, asked(1:2:end));
                if ~isempty(again), error('nirs4all:Argument', 'These rows already have a condition on %s: give both in one filter', again{1}); end
                own = [names; texts]; asked = [own(:).' asked];
            end
            made = self.with(self.select); others = find(strcmp(self.rows(1:2:end), 'filter'));
            made.rows([2 * others - 1, 2 * others]) = []; made.rows = [made.rows {'filter', nirs4all.internal.object(asked{:})}];
        end
        function made = average_scans(self, varargin)
            %AVERAGE_SCANS One prediction for each sample, as in Models.
            made = self.with([self.select {nirs4all.internal.averaging(varargin)}]);
        end
        function made = with_measured(self, values)
            %WITH_MEASURED The same predictions with the values that were measured after them.
            %   VALUES has one line for each row, or a struct or a table with sample_ids and one column for each
            %   target. This is for the predictions of new samples and of another program.
            ids = {};
            if isa(values, 'table'), values = table2struct(values, 'ToScalar', true); end
            if isstruct(values) && isfield(values, 'sample_ids'), ids = values.sample_ids; values = rmfield(values, 'sample_ids'); end
            [names, columns] = nirs4all.internal.targetColumns('measured', values, {}, max(numel(self.targets), 1));
            if numel(names) > 1 && ~any(names{1} == '.'), names = cellfun(@(one) ['measured.' one.name], self.targets, 'UniformOutput', false); end
            if ~isempty(ids), [~, ids] = nirs4all.internal.nameList(ids, 'sample_ids', numel(columns{1})); names = [{'sample_ids'} names]; columns = [{ids} columns]; end
            frame = nirs4all.internal.predictionFrame(nirs4all.internal.object('predictions', self.source()), names, columns);
            made = nirs4all.internal.Predictions(nirs4all.internal.made('with_measured', frame)); made.calibration = self.calibration;
        end

        function value = score(self, varargin)
            %SCORE One score of these rows, as score('rmse'). A metric of yours is a function of the measured and the
            %   predicted values, or an object with a method score, as in Model.score.
            value = nirs4all.internal.scoreOf(self.results, self.select, self.asked(), 'metric', nirs4all.internal.given({'metric'}, varargin));
        end
        function rows = scores(self, varargin)
            %SCORES All the scores of these rows. each adds a line for each 'target', 'class' or 'fold'.
            rows = self.results.table(self.select, nirs4all.internal.request('what', 'scores', nirs4all.internal.given({'each'}, varargin)), self.asked());
        end
        function [rows, notes] = table(self, varargin)
            %TABLE The rows. layout is 'long', a line for each sample and model, or 'wide', a column for each model.
            found = self.answer(nirs4all.internal.given({'layout'}, varargin)).tables;
            rows = nirs4all.internal.native(found.names, found.columns); notes = found.notes;
        end
        function drawn = chart(self, name, varargin)
            %CHART The description of a chart of these rows. With file, a .svg or .png, the chart is in this file.
            drawn = nirs4all.internal.chartOf(self.results, self.select, self.asked(), name, varargin);
        end
        function path = save(self, path, varargin)
            %SAVE Write the rows in a file: csv, parquet, md, tex, html or json, as its suffix says.
            %   Options: layout, as in table, and digits.
            o = nirs4all.internal.given({'layout', 'digits'}, varargin); layout = ''; if isfield(o, 'layout'), layout = jsonencode(o.layout); o = rmfield(o, 'layout'); end
            path = nirs4all.internal.saved(self.results, self.select, nirs4all.internal.object('what', '"predictions"', self.rows{:}, 'layout', layout), o, path);
        end
        function said = text(self)
            %TEXT What a person reads first.
            said = self.results.ask(self.select, nirs4all.internal.request('what', 'text'), self.asked()).text;
        end
        function disp(self), fprintf('%s\n', self.text()); end
    end
    methods (Hidden)
        function path = folder(self)
            %FOLDER The folder of the predictions of one model.
            if isempty(self.own)
                self.own = self.results; if ~self.whole(), self.own = self.written(); end
            end
            path = self.own.places(); path = path{1};
        end
        function text = source(self)
            %SOURCE The JSON that names these predictions for a command of Core.
            kept = self.results.stored;
            if self.whole() && ~isempty(kept), text = nirs4all.internal.object('workspace', jsonencode(kept.path), 'saved_predictions', kept.saved, 'pins', kept.pins);
            else, text = jsonencode(self.folder()); end
        end
        function made = calibrated(self, calibration)
            %CALIBRATED The same predictions with the intervals of a calibration, the JSON of one or the path of its file.
            results = nirs4all.internal.made('predict_calibrated', nirs4all.internal.object('calibration', calibration, 'predictions', self.source()));
            nirs4all.internal.warn(struct('warnings', {results.warnings}));
            made = nirs4all.internal.Predictions(results); made.calibration = calibration;
        end
    end
    methods (Access = private)
        function made = with(self, select)
            made = nirs4all.internal.Predictions(self.results, select, struct());
            made.rows = self.rows; made.alone = self.alone; made.calibration = self.calibration;
        end
        % Whether these are all the rows of results that hold nothing else.
        function answer = whole(self), answer = self.alone && isempty(self.select) && isempty(self.rows); end
        function results = written(self)
            found = self.answer(); text = @(name) nirs4all.internal.member(found.record, name);
            if isempty(text('model')) || isempty(text('partition'))
                error('nirs4all:Argument', 'Take the predictions of one model and of one partition: result.best.predictions(''test'')');
            end
            said = nirs4all.internal.object('name', text('model'), 'dataset', text('dataset'), 'partition', text('partition'), 'task', text('task'), 'classes', text('classes'));
            keep = ~ismember(found.tables.names, {'fold', 'partition'});
            results = nirs4all.internal.made('predictions', nirs4all.internal.predictionFrame(said, found.tables.names(keep), found.tables.columns(keep)));
        end
        function text = asked(self), text = nirs4all.internal.object(self.rows{:}); end
        function found = answer(self, o)
            if nargin < 2, o = struct(); end
            if isempty(fieldnames(o)) && ~isempty(self.held), found = self.held; return; end
            layout = ''; if isfield(o, 'layout'), layout = jsonencode(o.layout); end
            found = self.results.ask(self.select, nirs4all.internal.object('what', '"predictions"', self.rows{:}, 'layout', layout));
            if isempty(layout), self.held = found; end
        end
        function value = fact(self, name), facts = nirs4all.internal.decode(self.answer().record); value = facts.(name); end
        function values = column(self, name)
            found = self.answer().tables; at = find(strcmp(found.names, name), 1);
            values = []; if ~isempty(at), values = found.columns{at}; end
        end
        % What all the rows share, or the column that says it for each one.
        function values = either(self, name)
            values = self.column(name); if isempty(values), values = self.fact(name); end
        end
        function [columns, names] = named(self, word)
            found = self.answer().tables; [columns, names] = nirs4all.internal.under(found.names, found.columns, word);
        end
        function values = matrix(self, word)
            values = self.column(word); if isempty(values), columns = self.named(word); values = horzcat(columns{:}); end
        end
    end
end
