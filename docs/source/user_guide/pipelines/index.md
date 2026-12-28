# Pipelines

Beyond a list of steps: branches, stacks, several sources and searches.

```{toctree}
:maxdepth: 2

writing_pipelines
branching
merging
stacking
multi_source
generators
structure_search
other_languages
```

| Page | Content |
| --- | --- |
| {doc}`writing_pipelines` | How to write a recipe, in Python or in a file. Start here |
| {doc}`branching` | Parallel paths with other preprocessings, or one path for each group of samples |
| {doc}`merging` | Put the features or the predictions of the branches together |
| {doc}`stacking` | A model that learns from the predictions of other models |
| {doc}`multi_source` | One path for each source of data |
| {doc}`generators` | Compare many variants of a recipe |
| {doc}`structure_search` | Find which steps and which model to keep |
| {doc}`other_languages` | Steps of R, Octave or JavaScript in a recipe of Python |

## Pipeline Patterns

### Sequential Pipeline
```python
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from n4m import roles

pipeline = [
    roles.SNV(),
    MinMaxScaler(),
    KFold(n_splits=5),
    {"model": PLSRegression(10)}
]
```

### Branching Pipeline
```python
from n4m import roles
from sklearn.linear_model import Ridge

pipeline = [
    KFold(n_splits=5),
    {"branch": [
        [roles.SNV(), PLSRegression(10)],
        [roles.MSC(), RandomForestRegressor()]
    ]},
    {"merge": "predictions"},  # The predictions of the two models...
    {"model": Ridge()}         # ...are the inputs of this one
]
```

### Generator Pipeline
```python
pipeline = [
    KFold(n_splits=5),
    {"_or_": [roles.SNV, roles.MSC, roles.Detrend]},  # Try each preprocessing
    {"_range_": [1, 20, 2], "param": "n_components", "model": PLSRegression}  # Sweep n_components
]
```

## See Also

- {doc}`/reference/pipeline_syntax` - Complete syntax reference
- {doc}`/reference/generator_keywords` - Generator syntax (`_or_`, `_range_`)
- {doc}`/reference/operator_catalog` - All available operators
