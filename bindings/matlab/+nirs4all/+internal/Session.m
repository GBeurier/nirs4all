classdef Session < handle
    %SESSION A recipe with its options and its last model. Make it with nirs4all.session.
    properties
        model = []
    end
    properties (SetAccess = private)
        pipeline
        options
    end
    methods
        function self = Session(pipeline, options)
            self.pipeline = pipeline; self.options = options;
        end
        function result = run(self, dataset, varargin)
            %RUN Train the recipe of the session. An option given here goes before the one of the session.
            if isempty(self.pipeline), error('nirs4all:Argument', 'This session has no recipe: give one to nirs4all.session'); end
            result = nirs4all.run(self.pipeline, dataset, self.options{:}, varargin{:}); self.model = result;
        end
        function disp(self)
            state = 'no model yet'; if ~isempty(self.model), state = 'trained'; end
            fprintf('  <session: %s>\n', state);
        end
    end
end
