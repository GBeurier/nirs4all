function lock = resolvePythonRuntime(requirements, python, uv, wheelhouse)
%RESOLVEPYTHONRUNTIME Lock the packages of a Python for a recipe, from a folder of wheels.
lock = nirs4all.command('runtime-resolve-python', struct('python', python, 'uv', uv, 'wheelhouse', wheelhouse), requirements);
end
