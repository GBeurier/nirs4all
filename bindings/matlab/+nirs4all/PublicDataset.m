classdef PublicDataset
    % Thin host projection; IO owns identity alignment and dataset validation.
    properties (SetAccess = private)
        record
        json
        coreCli
    end
    methods
        function obj = PublicDataset(value, coreCli)
            if nargin < 2, coreCli = ''; end
            obj.coreCli = nirs4all.nativeCli(coreCli);
            [obj.json, obj.record] = obj.invoke(value, 'dataset-normalize');
        end
        function result = sampleIds(obj)
            result = obj.record.dataset.sample_ids;
        end
        function result = rawSources(obj)
            [~, result] = obj.invoke(obj.json, 'dataset-u07-sources');
        end
        function result = toJSON(obj)
            result = obj.json;
        end
        function [json, result] = invoke(obj, value, command)
            if isstring(value), value = char(value); end
            if ischar(value) && exist(value, 'file') == 2, value = fileread(value); end
            if ~isstruct(value) && ~ischar(value), error('nirs4all:dataset', 'Dataset must be an IO record, JSON text or JSON file'); end
            try
                [result, json] = nirs4all.workflowCli(obj.coreCli, command, value, struct());
            catch err
                if ~strcmp(err.identifier, 'nirs4all:NativeWorkflow'), rethrow(err); end
                error('nirs4all:dataset', 'Native IO validation refused: %s', err.message);
            end
        end
    end
end
