function lock = resolveRRuntime(requirements, bundle)
%RESOLVERRUNTIME Lock the packages of an R for a recipe, from a bundle of packages.
lock = nirs4all.command('runtime-resolve-r', struct('bundle', bundle), requirements);
end
