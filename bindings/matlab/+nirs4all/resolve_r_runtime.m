function lock = resolve_r_runtime(requirements, bundle)
%RESOLVE_R_RUNTIME Lock the packages of an R for a recipe, from a bundle of packages.
lock = nirs4all.command('resolve_r_runtime', struct('bundle', bundle), requirements);
end
