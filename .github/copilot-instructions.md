# Instructions for coding assistants

Read [AGENTS.md](../AGENTS.md) first: it holds the rules of this repository. This page gives the facts that a first
change needs.

## What this package is

`nirs4all` is the Python binding of nirs4all Core. Core runs the recipes: folds, variants, search, selection, final
model, scores, workspaces and `.n4a` files. This package reads Python objects, runs the operators of Python libraries
when Core asks, and returns the results. The [architecture](../docs/source/developer/architecture.md) has the map of the
modules.

```python
import nirs4all
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

pipeline = [roles.SNV(), KFold(5, shuffle=True, random_state=1), PLSRegression(10)]
result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1)
print(result.cv_best_score, result.best_rmse)
result.export("model.n4a")
prediction = nirs4all.predict("model.n4a", X_new)
```

## Facts that are easy to get wrong

- The preprocessing, splitters, filters and PLS methods come from `n4m.roles`: `from n4m import roles`. The package
  `nirs4all.operators` holds only what Methods does not have, such as `MetaModel` and the networks.
- There is no controller registry, no `PipelineRunner` and no option `engine`. A class with `fit` and `transform` or
  `predict` is a step of a recipe as it is.
- `row["scores"]["val"]["rmse"]` is a metric of a row. `row["rmse"]` does not exist.
- `result.best` is the row of the final model. `result.cv_best` is its row in cross-validation.
- A recipe that Core refuses raises `nirs4all.UnsupportedRecipe` or `ValueError`. Read the message: do not work around
  it in this package.
- A splitter that draws needs a `random_state`, and so does `run`.

## Where to read

| Question | Page |
| --- | --- |
| The words of a recipe | [Pipeline keywords](../docs/source/reference/pipeline_keywords.md) |
| How to write a recipe, with examples | [Onboarding](../docs/source/ai_onboarding.md) |
| A name of version 1.10 | [Migration](../docs/source/migration/python_1_11.md) |
| A name of version 1.6 | [Migration from 1.6](../docs/source/migration/python_1_6.md) |
| Commands, tests and checks | [Agent workflow](../docs/AGENT_WORKFLOW.md) |
