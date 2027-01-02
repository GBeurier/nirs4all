classdef Workspace < handle
    %WORKSPACE A folder that keeps runs, recipes, records and predictions. nirs4all.open_workspace gives it.
    %   It reads and writes the revision that it opened: after a write by another program, open the folder again.
    %
    %   Example:
    %     workspace = nirs4all.open_workspace('project');
    %     workspace.add(result, 'project', 'wheat');
    %     workspace.results('project', 'wheat').models.top(3).table()
    properties (SetAccess = private)
        path
        workspace_id
        revision
    end
    methods
        function self = Workspace(path, workspace_id, revision)
            self.path = path; self.workspace_id = workspace_id; self.revision = revision;
        end
        function found = results(self, varargin)
            %RESULTS The runs with these values. Options: run, dataset, status, project, each one or several, and
            %   started, a struct with the first and the last day in min and max.
            filter = nirs4all.internal.toJSON(nirs4all.internal.given({'run', 'dataset', 'status', 'project', 'started'}, varargin));
            found = nirs4all.internal.Results({}, {}, 'stored', self.stored(filter, ''));
        end
        function ids = add(self, results, varargin)
            %ADD Keep results, or the folder that their save wrote. The answer has the ids of the runs.
            o = nirs4all.internal.given({'project'}, varargin); project = ''; if isfield(o, 'project'), project = jsonencode(o.project); end
            ids = {};
            if ischar(results), folders = {nirs4all.internal.fullPath(results)}; else, folders = results.places(); end
            for folder = folders
                added = self.ask('add', 'results', jsonencode(folder{1}), 'project', project);
                ids = [ids cellfun(@(run) run.run_id, nirs4all.internal.cells(added.runs), 'UniformOutput', false)]; %#ok<AGROW>
            end
        end
        function remove_run(self, run)
            %REMOVE_RUN Remove one or several runs, finished or failed.
            self.ask('remove_run', 'run', nirs4all.internal.toJSON(run));
        end
        function freed = remove_predictions(self, run, models, varargin)
            %REMOVE_PREDICTIONS Remove the predictions and the files of models. Their scores stay, and FREED counts the
            %   bytes. With dry_run, true, nothing goes.
            o = nirs4all.internal.given({'dry_run'}, varargin); dry_run = ''; if isfield(o, 'dry_run'), dry_run = jsonencode(o.dry_run); end
            freed = self.ask('remove_predictions', 'run', jsonencode(run), 'models', nirs4all.internal.toJSON(models), 'dry_run', dry_run);
        end
        function set_project(self, run, project)
            %SET_PROJECT Put one or several runs in a project.
            self.ask('set_project', 'run', nirs4all.internal.toJSON(run), 'project', jsonencode(project));
        end
        function rows = projects(self)
            %PROJECTS The projects with their number of runs.
            rows = self.listed({'project', 'n_runs'}, 'projects');
        end
        function rename_project(self, project, name)
            self.ask('rename_project', 'project', jsonencode(project), 'new_name', jsonencode(name));
        end
        function save_predictions(self, predictions, name, metadata)
            %SAVE_PREDICTIONS Keep the predictions of new samples under a name. METADATA is a struct of facts about them.
            if nargin < 4, metadata = []; end
            self.ask('save_predictions', 'predictions', jsonencode(predictions.folder()), 'saved_as', jsonencode(name), 'metadata', nirs4all.internal.optional(metadata));
        end
        function found = load_predictions(self, name)
            %LOAD_PREDICTIONS The predictions that the workspace keeps under this name.
            found = nirs4all.internal.Predictions(nirs4all.internal.Results({}, {}, 'stored', self.stored('', jsonencode(name))));
        end
        function rows = saved_predictions(self)
            %SAVED_PREDICTIONS What load_predictions can read, newest first.
            rows = self.listed({'predictions', 'dataset', 'task', 'model', 'n_rows'}, 'saved_predictions');
        end
        function id = save_recipe(self, name, recipe, varargin)
            %SAVE_RECIPE Keep a recipe. Options: category, description, tags, and replace, true to take the place of the
            %   recipe with this name. With [] for RECIPE, from_run names the run whose recipe to keep.
            o = nirs4all.internal.given({'category', 'description', 'tags', 'replace', 'from_run'}, varargin); pairs = {};
            for option = fieldnames(o).'
                if strcmp(option{1}, 'tags'), value = nirs4all.internal.list(o.tags); else, value = nirs4all.internal.toJSON(o.(option{1})); end
                pairs = [pairs {option{1}, value}]; %#ok<AGROW>
            end
            found = self.ask('save_recipe', 'recipe_id', jsonencode(name), 'recipe', nirs4all.internal.optional(recipe, @nirs4all.internal.recipeText), pairs{:});
            id = found.recipe_id;
        end
        function found = recipe(self, recipe_id), found = self.ask('read_recipe', 'recipe_id', jsonencode(recipe_id)); end
        function rows = find_recipes(self, varargin)
            %FIND_RECIPES The recipes of a category, with one of the tags, or with a part of a text.
            o = nirs4all.internal.given({'category', 'tags', 'text'}, varargin); pairs = {};
            for option = fieldnames(o).'
                if strcmp(option{1}, 'tags'), value = nirs4all.internal.list(o.tags); else, value = jsonencode(o.(option{1})); end
                pairs = [pairs {option{1}, value}]; %#ok<AGROW>
            end
            rows = self.listed({'recipe_id', 'category', 'description', 'tags'}, 'find_recipes', pairs{:});
        end
        function remove_recipe(self, recipe_id), self.ask('remove_recipe', 'recipe_id', jsonencode(recipe_id)); end
        function found = record(self, profile, record_id)
            %RECORD A record by its profile, as 'conformal' or 'robustness', and its id.
            found = self.ask('read_record', 'profile', jsonencode(profile), 'record_id', jsonencode(record_id));
        end
        function found = records(self, profile, varargin)
            %RECORDS The records of a profile, in a cell array. Options: offset and limit.
            o = nirs4all.internal.given({'offset', 'limit'}, varargin); pairs = {};
            for option = fieldnames(o).', pairs = [pairs {option{1}, nirs4all.internal.toJSON(o.(option{1}))}]; end %#ok<AGROW>
            found = nirs4all.internal.cells(self.ask('read_records', 'profile', jsonencode(profile), pairs{:}));
        end
        function copied = merge(self, source, varargin)
            %MERGE Copy what another workspace has and this one does not, of one or several datasets with dataset.
            o = nirs4all.internal.given({'dataset'}, varargin); dataset = ''; if isfield(o, 'dataset'), dataset = nirs4all.internal.toJSON(o.dataset); end
            if ~ischar(source), source = source.path; end
            copied = self.ask('merge', 'source', nirs4all.internal.pathJSON(source), 'dataset', dataset);
        end
        function path = backup(self, path)
            %BACKUP Copy the workspace to a new folder, without the files that nothing uses.
            path = nirs4all.internal.fullPath(path); self.ask('backup', 'path', jsonencode(path));
        end
        function path = export(self, path)
            %EXPORT Write the workspace in one file that nirs4all.import_workspace reads.
            path = nirs4all.internal.fullPath(path); self.ask('pack', 'path', jsonencode(path));
        end
        function found = index(self)
            %INDEX All the entries of the workspace.
            found = self.ask('list');
        end
        function close(self) %#ok<MANU>
            %CLOSE Nothing stays open between two calls in this language.
        end
        function disp(self), fprintf('  <workspace %s, revision %d>\n', self.path, self.revision); end
    end
    methods (Hidden)
        function [result, text] = ask(self, name, varargin)
            %ASK One operation of Core. The pairs are its fields, as JSON.
            [result, text] = nirs4all.internal.operate(self.path, name, nirs4all.internal.object('name', jsonencode(name), varargin{:}), ...
                {'opened_revision', jsonencode(self.revision), 'expected_workspace_id', jsonencode(self.workspace_id)}, struct());
            self.moved(nirs4all.internal.fromJSON(nirs4all.internal.member(text, 'revision')));
        end
        function [path, pins] = seen(self)
            %SEEN The folder, and the state that the user saw, as JSON.
            path = self.path; pins = jsonencode(struct('expected_workspace_id', self.workspace_id, 'opened_revision', self.revision));
        end
        function moved(self, revision), self.revision = revision; end
    end
    methods (Access = private)
        function rows = listed(self, names, name, varargin)
            [~, text] = self.ask(name, varargin{:});
            rows = nirs4all.internal.listed(nirs4all.internal.member(text, 'result'), names);
        end
        function from = stored(self, filter, saved)
            pins = jsonencode(struct('at_revision', self.revision, 'expected_workspace_id', self.workspace_id));
            from = struct('path', self.path, 'filter', filter, 'saved', saved, 'pins', pins);
        end
    end
end
