classdef Models
    %MODELS A selection of the models of Results.
    %   filter, sort, top, score_on and average_scans give a new selection and ask nothing. They apply in the order
    %   of the calls. models(1) is the first model, and numel(models) or length(models) their number. To visit
    %   them, write for k = 1:numel(models), model = models(k); ... end.
    %
    %   Example:
    %     chosen = result.models.filter('name', 'PLS*').sort('cv.rmse');
    %     chosen.table('columns', {'name', 'cv.rmse', 'test.rmse'})
    %     chosen(1).score('test.rmse')
    properties (Hidden, SetAccess = private)
        results
        select = {}   % the operations, as JSON
    end
    methods
        function self = Models(results, select), self.results = results; self.select = select; end

        function made = filter(self, varargin)
            %FILTER Keep the models whose fields have these values, as filter('name', 'SNV*', 'dataset', {'corn', 'wheat'}).
            %   A value is one value, a list, a pattern, or limits as struct('min', 2). params, scores and choices
            %   take a struct or pairs: filter('scores', {'cv.rpd', struct('min', 2)}). [] is no value.
            pairs = nirs4all.internal.conditions(varargin);
            made = self.with(nirs4all.internal.object('op', '"filter"', 'where', nirs4all.internal.object(pairs{:})));
        end
        function made = sort(self, varargin)
            %SORT Order the models by a score. Options: by, by default the score that chose, and descending.
            made = self.with(nirs4all.internal.request('op', 'sort', nirs4all.internal.given({'by', 'descending'}, varargin)));
        end
        function made = top(self, n, varargin)
            %TOP The N best models, by the score BY. With each, a field or several, the best ones of each of their values.
            o = nirs4all.internal.given({'by', 'each'}, varargin); o.n = n;
            made = self.with(nirs4all.internal.request('op', 'top', o));
        end
        function model = get(self, model)
            %GET The model with this id, or at this place from one.
            if isnumeric(model) && model < 1, error('nirs4all:Argument', 'The first model is at the place 1'); end
            if isnumeric(model), model = sprintf('%d', model - 1); else, model = jsonencode(char(model)); end
            select = [self.select {nirs4all.internal.object('op', '"get"', 'models', ['[' model ']'])}];
            found = nirs4all.internal.parts(nirs4all.internal.member(self.results.recall(select, 'models').record, 'models'));
            model = nirs4all.internal.Model(self.results, found{1}, self.scoring());
        end
        function made = score_on(self, varargin)
            %SCORE_ON Count the scores by unit, 'scan' or 'sample', or on one target or one output.
            made = self.with(nirs4all.internal.request('op', 'score_on', nirs4all.internal.given({'unit', 'target', 'output'}, varargin)));
        end
        function made = average_scans(self, varargin)
            %AVERAGE_SCANS Join the scans of each sample before the scores. by names metadata columns, by default those
            %   of the repetitions. Other options: method, exclude_outliers, outlier_level, and weights, a column.
            made = self.with(nirs4all.internal.averaging(varargin));
        end

        function [rows, notes] = table(self, varargin)
            %TABLE One line for each model. Options: columns, offset and limit. NOTES say how the lines were made.
            asked = nirs4all.internal.request('what', 'table', nirs4all.internal.given({'columns', 'offset', 'limit'}, varargin), {'columns'});
            [rows, notes] = self.results.table(self.select, asked);
        end
        function found = predictions(self, varargin)
            %PREDICTIONS The predictions of these models. Options: partition, one or several of 'cv', 'validation', 'test',
            %   'train' and 'new', by default the rows that chose the model, and predictor.
            o = nirs4all.internal.given({'partition', 'predictor'}, varargin);
            found = nirs4all.internal.Predictions(self.results, self.select, o);
        end
        function rows = sample_errors(self, varargin)
            %SAMPLE_ERRORS The errors of the models on each sample of a partition.
            rows = self.asked('sample_errors', {'partition'}, varargin);
        end
        function rows = scores(self, varargin)
            %SCORES All the scores. each adds a line for each 'target', 'class' or 'fold'.
            rows = self.asked('scores', {'each'}, varargin);
        end
        function rows = folds(self), rows = self.asked('folds', {}, {}); end
        function [rows, notes] = compare(self, varargin)
            %COMPARE The models and a reference on the samples that they share.
            %   Options: reference, the id of a model or 'all' for each pair, score, test, adjust, group, level and random_state.
            [rows, notes] = self.asked('compare', {'reference', 'score', 'test', 'adjust', 'group', 'level', 'random_state'}, varargin);
        end
        function rows = summary(self, varargin)
            %SUMMARY Count, mean, deviation, quartiles and limits of the scores for each group of models.
            %   Options: each, the fields that make the groups, scores, folds and level.
            rows = self.asked('summary', {'each', 'scores', 'folds', 'level'}, varargin);
        end
        function rows = consensus(self, varargin)
            %CONSENSUS One rank of the recipes over several datasets. Options: by, over and method.
            rows = self.asked('consensus', {'by', 'over', 'method'}, varargin);
        end
        function rows = report(self, varargin)
            %REPORT The usual table of a calibration. vocabulary is 'nirs' or 'ml'.
            rows = self.asked('report', {'vocabulary'}, varargin);
        end
        function chains = top_preprocessings(self, varargin)
            %TOP_PREPROCESSINGS The best different chains of preprocessing. Each one is a cell array of steps for a recipe.
            %   Options: n, by, the score, and exclude, names of steps to leave out.
            asked = nirs4all.internal.request('what', 'top_preprocessings', nirs4all.internal.given({'n', 'by', 'exclude'}, varargin));
            steps = nirs4all.internal.parts(nirs4all.internal.member(self.results.ask(self.select, asked).record, 'steps'));
            chains = cellfun(@(chain) nirs4all.internal.cells(nirs4all.internal.decode(chain)), steps, 'UniformOutput', false);
        end
        function rows = timings(self), rows = self.asked('timings', {}, {}); end
        function rows = provenance(self), rows = self.asked('provenance', {}, {}); end
        function drawn = chart(self, name, varargin)
            %CHART The description of a chart of these models. With file, a .svg or .png, the chart is in this file.
            %   The other pairs are the options of the chart, and renderer a function of yours that draws it.
            drawn = nirs4all.internal.chartOf(self.results, self.select, '', name, varargin);
        end
        function path = save(self, path, varargin)
            %SAVE Write a table in a file: csv, parquet, md, tex, html or json, as its suffix says.
            %   Options: what, 'table' by default, or 'report', 'summary', 'compare', 'consensus', 'scores' or
            %   'folds', caption, label and digits, and the options of the method with this name.
            if mod(numel(varargin), 2), varargin = [{'what'} varargin]; end
            o = nirs4all.internal.pairs(varargin); what = 'table'; if isfield(o, 'what'), what = o.what; o = rmfield(o, 'what'); end
            outside = struct();
            for name = intersect(fieldnames(o).', {'caption', 'label', 'digits'}), outside.(name{1}) = o.(name{1}); o = rmfield(o, name{1}); end
            content = nirs4all.internal.request('what', what, o, {'columns'});
            path = nirs4all.internal.saved(self.results, self.select, content, outside, path);
        end
        function said = text(self)
            %TEXT What a person reads first.
            said = self.results.ask(self.select, nirs4all.internal.request('what', 'text')).text;
        end

        function disp(self), fprintf('%s\n', self.text()); end
        function n = numel(self, varargin)
            n = 1; if isempty(varargin), n = numel(self.described()); end
        end
        function n = length(self), n = numel(self); end
        function k = end(self, varargin), k = numel(self); end
        function n = numArgumentsFromSubscript(varargin), n = 1; end
        function varargout = subsref(self, s)
            %SUBSREF models(k) is a model, and the calls after it are those of the model.
            if strcmp(s(1).type, '()')
                found = self.at(s(1).subs{1}); rest = s(2:end);
            else
                % The language runs one method with its arguments. The rest is for what it returned.
                last = 1; if numel(s) > 1 && strcmp(s(2).type, '()'), last = 2; end
                if last == numel(s), [varargout{1:max(1, nargout)}] = builtin('subsref', self, s); return; end
                found = builtin('subsref', self, s(1:last)); rest = s(last + 1:end);
            end
            if isempty(rest), varargout = {found}; else, [varargout{1:max(1, nargout)}] = subsref(found, rest); end
        end
    end
    methods (Access = private)
        function made = with(self, operation), made = nirs4all.internal.Models(self.results, [self.select {operation}]); end
        function [rows, notes] = asked(self, what, known, values)
            [rows, notes] = self.results.table(self.select, nirs4all.internal.request('what', what, nirs4all.internal.given(known, values)));
        end
        function found = described(self)
            found = nirs4all.internal.parts(nirs4all.internal.member(self.results.recall(self.select, 'models').record, 'models'));
        end
        function model = at(self, k)
            found = self.described();
            if ~isscalar(k) || k < 1 || k > numel(found), error('nirs4all:Argument', 'There are %d models: give one place from 1', numel(found)); end
            model = nirs4all.internal.Model(self.results, found{k}, self.scoring());
        end
        % The operations that say how a score is counted also hold for one model of the selection.
        function select = scoring(self)
            counts = cellfun(@(one) any(strncmp(one, {'{"op":"score_on"', '{"op":"average_scans"'}, 16)), self.select); select = self.select(counts);
        end
    end
end
