classdef ColumnModel
    methods (Static)
        function made = controller()
            made = nirs4all.controller('params', struct('index', 1), ...
                'fit', @(x, y, params) params.index, 'predict', @(index, x) x(:, index));
        end
    end
end
