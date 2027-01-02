classdef Dataset < handle
    %DATASET The rows of samples with their spectra, targets, metadata and folds. nirs4all.dataset gives it.
    %   It does not change: nirs4all.declare, nirs4all.add_samples and the other edits give a new one. nirs4all.rows, x, y,
    %   metadata, bands and dataset_summary read it, and every function that takes data takes it.
    %   record is the dataset in JSON, in the form nirs4all.dataset.v4 that every language reads.
    %
    %   Example:
    %     data = nirs4all.dataset([1 2; 3 4], [0.5; 0.7], 'name', 'wheat');
    %     nirs4all.y(data)
    %     fprintf('%s\n', data.record);
    properties (Dependent, SetAccess = private)
        record
    end
    properties (Hidden, SetAccess = private)
        operands     % the other inputs of the steps, as JSON
    end
    properties (Access = private)
        kept         % the temporary folder whose file `data` Core reads, or [] before the first use
        matrices     % the spectra of each source, or {} while they are only in the file
        rows         % what the questions and the edits need of the rows, in the form of Core, or [] before the first one
    end
    methods
        function self = Dataset(operands, kept, matrices, rows)
            if nargin < 4, rows = []; end
            self.operands = operands; self.kept = kept; self.matrices = matrices; self.rows = rows;
        end
        function text = get.record(self)
            own = nirs4all.internal.Folder();
            nirs4all.internal.call('dataset', struct('data', {{self.file()}}, 'record', own.at('record')));
            text = native2unicode(nirs4all.internal.readBytes(own.at('record')), 'UTF-8');
        end
        function disp(self)
            self.open(); if isempty(self.rows), fprintf('  <dataset>\n'); return; end
            info = nirs4all.dataset_summary(self);
            fprintf('  <dataset %s: %d rows, sources %s>\n', info.name, info.num_samples, strjoin(cellfun(@(one) one.name, nirs4all.internal.cells(info.sources), 'UniformOutput', false), ', '));
        end
    end
    methods (Hidden)
        function kept = file(self)
            %FILE The folder whose file `data` holds the dataset for the option --data of a command.
            if isempty(self.kept)
                made = nirs4all.internal.Folder(); names = arrayfun(@(k) sprintf('source %d', k), 1:numel(self.matrices), 'UniformOutput', false);
                arrays = [names; self.matrices]; nirs4all.internal.writeFrame(made.at('data'), struct('arrays', {arrays(:).'}, 'view', self.rows));
                self.kept = made;
            end
            kept = self.kept;
        end
        function check(self)
            %CHECK Let Core read the dataset, and tell its warnings.
            nirs4all.internal.warn(nirs4all.internal.call('dataset', struct('data', {{self.file()}}), nirs4all.internal.object('operands', self.operands)));
        end
        function made = with_operands(self, operands), made = nirs4all.internal.Dataset(operands, self.kept, self.matrices, self.rows); end
        function found = spectra(self, positions)
            %SPECTRA The matrix of each source, in the order of the rows or at these positions.
            self.open();
            if isempty(self.matrices)
                frame = nirs4all.internal.readFrame(self.kept.at('data')); self.matrices = frame.arrays; described = nirs4all.internal.decode(frame.record);
                if isfield(described, 'dataset')   % the arrays after those of its sources are its other tables
                    self.matrices = cellfun(@(source) frame.arrays{source.array.array + 1}, nirs4all.internal.cells(described.dataset.dataset.sources), 'UniformOutput', false);
                end
            end
            found = self.matrices; if nargin > 1, found = cellfun(@(X) X(positions, :), found, 'UniformOutput', false); end
        end
        function [names, columns, own] = ask(self, question, fields, lists)
            %ASK A question about the rows, with the options FIELDS, pairs of a name and its JSON, and LISTS, pairs of a
            %   name and many cells. NAMES and COLUMNS are the fields and the lists of the answer, which is the file
            %   `answer` of the temporary folder OWN.
            own = nirs4all.internal.Folder(); nirs4all.internal.call(question, struct(), self.message(fields, lists), own.at('answer'));
            answer = nirs4all.internal.readFrame(own.at('answer')); [texts, names] = nirs4all.internal.parts(answer.record);
            columns = [cellfun(@nirs4all.internal.decode, texts, 'UniformOutput', false) answer.tables.columns]; names = [names answer.tables.names];
        end
        function made = edit(self, change, fields, lists, X)
            %EDIT A new dataset after a change, with the options of ask. X has the spectra of new rows.
            if nargin > 4
                [sources, more] = nirs4all.internal.datasetSources(X); sources = cellfun(@(one) nirs4all.internal.object(one{:}), sources, 'UniformOutput', false);
                shapes = cellfun(@(one) nirs4all.internal.list(size(one)), more, 'UniformOutput', false);
                fields = [fields {'sources', ['[' strjoin(sources, ',') ']'], 'shapes', ['[' strjoin(shapes, ',') ']']}];
            end
            answer = nirs4all.internal.call(change, struct(), self.message(fields, lists)); said = nirs4all.internal.decode(answer.record);
            for name = {'warning', 'earlier'}
                if isfield(said, name{1}) && ~isempty(said.(name{1})), warning('nirs4all:Dataset', '%s', said.(name{1})); end
            end
            blocks = self.spectra();
            if nargin > 4
                order = nirs4all.internal.cells(said.order);
                for i = 1:numel(order)
                    block = more{order{i}.source + 1}; if ~isempty(order{i}.columns), block = block(:, order{i}.columns + 1); end
                    blocks{i} = [blocks{i}; block];
                end
            end
            made = nirs4all.internal.Dataset(self.operands, [], blocks, answer.files(1).bytes);
        end
    end
    methods (Access = private)
        function frame = message(self, fields, lists)
            self.open(); [columns, others] = nirs4all.internal.columnsOf(lists);
            frame = struct('record', nirs4all.internal.object('options', nirs4all.internal.object(fields{:}, others{:})), 'columns', {columns}, 'view', self.rows);
        end
        % The first question or edit needs the rows. Core puts those of a partition together, so their order can change.
        function open(self)
            if ~isempty(self.rows), return; end
            frame = nirs4all.internal.readFrame(self.kept.at('data'), false);
            if isempty(frame.files)
                made = nirs4all.internal.Folder();
                nirs4all.internal.call('dataset', struct('data', {{self.kept}}, 'output_view', made.at('view')));
                frame = nirs4all.internal.readFrame(made.at('view'), false);
            end
            order = find(strcmp({frame.tables.name}, 'order'));
            if ~isempty(frame.files), self.rows = frame.files(1).bytes; end
            if ~isempty(order), self.matrices = cellfun(@(X) X(frame.tables(order).columns{1} + 1, :), self.matrices, 'UniformOutput', false); end
        end
    end
end
