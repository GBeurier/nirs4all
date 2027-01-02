classdef MeanShift
    %MEANSHIFT A metric with a parameter: the mean of predicted minus measured, times scale.
    properties
        scale = 1
    end
    methods
        function self = MeanShift(scale), if nargin, self.scale = scale; end, end
        function value = score(self, measured, predicted), value = self.scale * mean(predicted - measured); end
    end
end
