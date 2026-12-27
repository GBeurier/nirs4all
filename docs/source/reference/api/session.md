# Session API Reference

A session holds options that several runs share, or one recipe that you train, use and save.

## Share options

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

recipe = [KFold(3), PLSRegression(5)]
forest = [KFold(3), RandomForestRegressor(20)]

with nirs4all.session(random_state=1, workspace_path="project", verbose=0) as shared:
    first = nirs4all.run(recipe, "sample_data/regression.yaml", session=shared)
    second = nirs4all.run(forest, "sample_data/regression.yaml", session=shared, n_jobs=2)

print(first.best_score, second.best_score)
```

An option that you give to `run` replaces the one of the session. The results stay open after the `with` block.

## Train, use and save one recipe

```python
session = nirs4all.Session(pipeline=recipe, name="protein", random_state=1)
session.run("sample_data/regression.yaml")
prediction = session.predict(X_new)
session.save("protein.n4a")

later = nirs4all.load_session("protein.n4a")
later.predict(X_new)
later.retrain((X_train, y_train))
```

`retrain` replaces the model of the session. Leaving the `with` block, or `session.close()`, forgets the model.
A closed session raises `nirs4all.SessionClosedError` when you use it again. A session keeps the model that it read:
another file at the same path changes nothing.

`load_session` also opens the files of nirs4all 1.10, to predict and to save.

A `.n4a` file with operators of Python libraries holds their fitted objects, and opening it can run code. Open only
the files of people you trust.

## Reference

```{eval-rst}
.. autoclass:: nirs4all.api.session.Session
   :members:
   :no-index:

.. autofunction:: nirs4all.api.session.session
   :no-index:

.. autofunction:: nirs4all.api.session.load_session
   :no-index:
```

## See also

- {doc}`/api/module_api` for the other functions
- {doc}`/user_guide/predictions/index` for predictions
