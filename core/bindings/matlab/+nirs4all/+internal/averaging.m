function text = averaging(values)
%AVERAGING The operation average_scans with the options that the user gave.
text = nirs4all.internal.request('op', 'average_scans', nirs4all.internal.given({'by', 'method', 'exclude_outliers', 'outlier_level', 'weights'}, values));
end
