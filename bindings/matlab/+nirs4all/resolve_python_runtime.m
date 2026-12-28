function lock = resolve_python_runtime(requirements, python, uv, wheelhouse)
%RESOLVE_PYTHON_RUNTIME Lock the packages of a Python for a recipe, from a folder of wheels.
lock = nirs4all.command('resolve_python_runtime', struct('python', python, 'uv', uv, 'wheelhouse', wheelhouse), requirements);
end
